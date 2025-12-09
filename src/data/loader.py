"""
Parallel data pipeline for RISC-V trace generation.

This module implements:
- TraceGenerator: Multi-process trace generation using torch.multiprocessing
- TransitionBuffer: Thread-safe buffer for storing transitions
- TraceDataset: IterableDataset for training
"""

import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Tuple
from collections import deque
import multiprocessing as mp

import numpy as np
import torch
from torch.utils.data import IterableDataset, DataLoader

from src.env.riscv_env import (
    RISCVEnv,
    EnvConfig,
    Action,
    Observation,
)
from src.data.curiosity import (
    PriorityMap,
    PriorityMapConfig,
    RandomPolicy,
    SimpleMLPPolicy,
    Transition,
    collate_transitions,
)

logger = logging.getLogger(__name__)


@dataclass
class TraceConfig:
    """Configuration for trace generation."""
    num_workers: int = -1  # -1 means use all CPU cores
    batch_size: int = 256
    buffer_size: int = 10000  # Size of the shared buffer
    episode_length: int = 100
    env_seed: Optional[int] = None
    use_mlp_policy: bool = False  # If False, use random policy
    priority_map_sync_interval: int = 1000  # Steps between priority map syncs
    

def worker_process(
    worker_id: int,
    config: TraceConfig,
    output_queue: "mp.Queue",
    priority_map_dict = None,
    stop_event = None,
) -> None:
    """
    Worker process that generates traces.
    
    Args:
        worker_id: Unique identifier for this worker
        config: Trace generation configuration
        output_queue: Queue to put generated transitions
        priority_map_dict: Shared dictionary for priority map updates
        stop_event: Event to signal worker to stop
    """
    # Set up environment
    env_config = EnvConfig(
        max_steps=config.episode_length,
        randomize_memory=True,
        seed=config.env_seed + worker_id if config.env_seed is not None else None,
    )
    env = RISCVEnv(env_config)
    
    # Set up policy
    rng = np.random.default_rng(config.env_seed + worker_id if config.env_seed else None)
    policy: Any  # Can be SimpleMLPPolicy or RandomPolicy
    
    if config.use_mlp_policy:
        policy = SimpleMLPPolicy()
        policy.eval()
    else:
        policy = RandomPolicy(seed=config.env_seed + worker_id if config.env_seed else None)
    
    # Set up priority map
    priority_map = PriorityMap()
    if priority_map_dict is not None:
        priority_map.from_dict(priority_map_dict)
    
    # Main loop
    obs = env.reset()
    steps = 0
    
    while stop_event is None or not stop_event.is_set():
        # Sample action
        if config.use_mlp_policy:
            action = policy.sample_action(obs, priority_map, rng)
        else:
            action = policy.sample_action(obs, priority_map)
        
        # Take step
        state_before = obs
        result = env.step(action)
        state_after = result.observation
        
        # Create transition
        transition = Transition(
            state_before=state_before,
            action=action,
            state_after=state_after,
            reward=result.reward,
            done=result.done or result.truncated,
            info=result.info,
        )
        
        # Put transition in queue (non-blocking to avoid deadlock)
        try:
            output_queue.put_nowait(transition.to_dict())
        except:
            # Queue full, skip this transition
            pass
        
        # Update state
        obs = state_after
        steps += 1
        
        # Reset if episode ended
        if result.done or result.truncated:
            obs = env.reset()
        
        # Periodically sync priority map
        if priority_map_dict is not None and steps % config.priority_map_sync_interval == 0:
            try:
                priority_map.from_dict(priority_map_dict)
            except:
                pass  # Ignore sync errors
    
    env.close()


class TraceGenerator:
    """
    Multi-process trace generator.
    
    Spawns worker processes that generate traces in parallel.
    """
    
    def __init__(self, config: Optional[TraceConfig] = None):
        self.config = config or TraceConfig()
        
        # Determine number of workers
        if self.config.num_workers < 0:
            self.config.num_workers = max(1, mp.cpu_count() - 1)
        
        # Shared resources
        self.output_queue: Any = None
        self.priority_map: PriorityMap = PriorityMap()
        self.manager: Any = None
        self.priority_map_dict: Any = None
        self.stop_event: Any = None
        self.workers: List[Any] = []
        
        self._started = False
    
    def start(self) -> None:
        """Start worker processes."""
        if self._started:
            return
        
        # Use spawn method for CUDA compatibility
        ctx = mp.get_context('spawn')
        
        # Create shared resources
        self.output_queue = ctx.Queue(maxsize=self.config.buffer_size)
        self.manager = ctx.Manager()
        self.priority_map_dict = self.manager.dict(self.priority_map.to_dict())
        self.stop_event = ctx.Event()
        
        # Start workers
        for i in range(self.config.num_workers):
            p = ctx.Process(
                target=worker_process,
                args=(
                    i,
                    self.config,
                    self.output_queue,
                    self.priority_map_dict,
                    self.stop_event,
                ),
            )
            p.daemon = True
            p.start()
            self.workers.append(p)
        
        self._started = True
        logger.info(f"Started {self.config.num_workers} trace generator workers")
    
    def stop(self) -> None:
        """Stop worker processes."""
        if not self._started:
            return
        
        # Signal workers to stop
        self.stop_event.set()
        
        # Wait for workers to finish
        for p in self.workers:
            p.join(timeout=5.0)
            if p.is_alive():
                p.terminate()
        
        self.workers.clear()
        self._started = False
        logger.info("Stopped trace generator workers")
    
    def update_priority_map(self, opcodes: np.ndarray, errors: np.ndarray) -> None:
        """
        Update the priority map with new error data.
        
        This should be called from the training loop after computing
        World Model prediction errors.
        
        Args:
            opcodes: Array of instruction opcodes
            errors: Array of corresponding prediction errors
        """
        self.priority_map.batch_update(opcodes, errors)
        
        # Update shared dict for workers
        if self.priority_map_dict is not None:
            try:
                new_dict = self.priority_map.to_dict()
                for key, value in new_dict.items():
                    self.priority_map_dict[key] = value
            except:
                pass  # Ignore sync errors
    
    def get_batch(self, batch_size: Optional[int] = None) -> Optional[Dict[str, np.ndarray]]:
        """
        Get a batch of transitions from the queue.
        
        Args:
            batch_size: Number of transitions to get (default: config.batch_size)
            
        Returns:
            Dictionary of batched numpy arrays, or None if queue is empty
        """
        if not self._started:
            self.start()
        
        batch_size = batch_size or self.config.batch_size
        transitions = []
        
        # Collect transitions from queue
        while len(transitions) < batch_size:
            try:
                trans_dict = self.output_queue.get_nowait()
                transitions.append(trans_dict)
            except:
                break  # Queue empty
        
        if not transitions:
            return None
        
        # Stack into batch
        result = {}
        for key in transitions[0].keys():
            result[key] = np.stack([t[key] for t in transitions])
        
        return result
    
    def __iter__(self) -> Iterator[Dict[str, np.ndarray]]:
        """Iterate over batches."""
        if not self._started:
            self.start()
        
        while True:
            batch = self.get_batch()
            if batch is not None:
                yield batch
    
    def __del__(self):
        """Cleanup on deletion."""
        self.stop()


class TraceDataset(IterableDataset):
    """
    PyTorch IterableDataset for trace generation.
    
    Wraps TraceGenerator to work with PyTorch DataLoader.
    """
    
    def __init__(self, config: Optional[TraceConfig] = None):
        super().__init__()
        self.config = config or TraceConfig()
        self.generator: Optional[TraceGenerator] = None
    
    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        """
        Iterate over batches of transitions.
        
        Yields:
            Dictionary of tensors for each batch
        """
        # Create generator in worker process
        if self.generator is None:
            self.generator = TraceGenerator(self.config)
            self.generator.start()
        
        for batch in self.generator:
            # Convert numpy arrays to tensors
            yield {
                key: torch.from_numpy(value)
                for key, value in batch.items()
            }
    
    def update_priority_map(self, opcodes: np.ndarray, errors: np.ndarray) -> None:
        """Update the priority map with new error data."""
        if self.generator is not None:
            self.generator.update_priority_map(opcodes, errors)
    
    def close(self) -> None:
        """Stop the generator."""
        if self.generator is not None:
            self.generator.stop()
            self.generator = None


def create_dataloader(
    config: Optional[TraceConfig] = None,
    pin_memory: bool = True,
) -> Tuple[DataLoader, TraceDataset]:
    """
    Create a DataLoader for trace generation.
    
    Args:
        config: Trace generation configuration
        pin_memory: Whether to pin memory for faster GPU transfer
        
    Returns:
        Tuple of (DataLoader, TraceDataset)
    """
    dataset = TraceDataset(config)
    
    # Note: We use num_workers=0 because TraceDataset already handles
    # parallelism internally with multiprocessing
    loader = DataLoader(
        dataset,
        batch_size=None,  # Batching is handled by TraceGenerator
        num_workers=0,
        pin_memory=pin_memory,
    )
    
    return loader, dataset


# ============================================================================
# Synchronous generation for testing/debugging
# ============================================================================

class SyncTraceGenerator:
    """
    Synchronous trace generator for testing and debugging.
    
    Generates traces in the main process without multiprocessing.
    """
    
    def __init__(
        self,
        env_config: Optional[EnvConfig] = None,
        priority_map: Optional[PriorityMap] = None,
        seed: Optional[int] = None,
        use_mlp_policy: bool = False,
    ):
        self.env = RISCVEnv(env_config or EnvConfig())
        self.priority_map = priority_map or PriorityMap()
        self.rng = np.random.default_rng(seed)
        
        if use_mlp_policy:
            self.policy = SimpleMLPPolicy()
            self.policy.eval()
        else:
            self.policy = RandomPolicy(seed=seed)
        
        self._obs = self.env.reset()
    
    def step(self) -> Transition:
        """
        Generate a single transition.
        
        Returns:
            Transition object
        """
        # Sample action
        if isinstance(self.policy, SimpleMLPPolicy):
            action = self.policy.sample_action(self._obs, self.priority_map, self.rng)
        else:
            action = self.policy.sample_action(self._obs, self.priority_map)
        
        # Take step
        state_before = self._obs
        result = self.env.step(action)
        state_after = result.observation
        
        # Create transition
        transition = Transition(
            state_before=state_before,
            action=action,
            state_after=state_after,
            reward=result.reward,
            done=result.done or result.truncated,
            info=result.info,
        )
        
        # Update state
        self._obs = state_after
        
        # Reset if episode ended
        if result.done or result.truncated:
            self._obs = self.env.reset()
        
        return transition
    
    def generate_batch(self, batch_size: int) -> List[Transition]:
        """
        Generate a batch of transitions.
        
        Args:
            batch_size: Number of transitions to generate
            
        Returns:
            List of Transition objects
        """
        return [self.step() for _ in range(batch_size)]
    
    def close(self) -> None:
        """Clean up resources."""
        self.env.close()
