#!/usr/bin/env python3
"""
Benchmark script for trace generation throughput.

Measures transitions/second to verify we can saturate the GPU.
Target: >10k transitions/sec
"""

import argparse
import time
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.loader import TraceConfig, TraceGenerator, SyncTraceGenerator
from src.env.riscv_env import EnvConfig


def benchmark_sync(num_steps: int = 10000) -> float:
    """
    Benchmark synchronous trace generation (single process).
    
    Args:
        num_steps: Number of transitions to generate
        
    Returns:
        Transitions per second
    """
    print(f"Benchmarking synchronous generation ({num_steps} steps)...")
    
    generator = SyncTraceGenerator(
        env_config=EnvConfig(max_steps=100, randomize_memory=True),
        seed=42,
    )
    
    start_time = time.perf_counter()
    
    for _ in range(num_steps):
        generator.step()
    
    elapsed = time.perf_counter() - start_time
    throughput = num_steps / elapsed
    
    generator.close()
    
    print(f"  Elapsed: {elapsed:.2f}s")
    print(f"  Throughput: {throughput:.1f} transitions/sec")
    
    return throughput


def benchmark_parallel(
    num_workers: int = -1,
    num_batches: int = 100,
    batch_size: int = 256,
    warmup_batches: int = 10,
) -> float:
    """
    Benchmark parallel trace generation.
    
    Args:
        num_workers: Number of worker processes (-1 = auto)
        num_batches: Number of batches to collect
        batch_size: Transitions per batch
        warmup_batches: Number of warmup batches before timing
        
    Returns:
        Transitions per second
    """
    config = TraceConfig(
        num_workers=num_workers,
        batch_size=batch_size,
        buffer_size=10000,
        episode_length=100,
        env_seed=42,
        use_mlp_policy=False,
    )
    
    print(f"Benchmarking parallel generation...")
    print(f"  Workers: {config.num_workers if config.num_workers > 0 else 'auto'}")
    print(f"  Batch size: {batch_size}")
    print(f"  Target batches: {num_batches}")
    
    generator = TraceGenerator(config)
    generator.start()
    
    # Warmup - let workers fill the queue
    print(f"  Warming up ({warmup_batches} batches)...")
    warmup_count = 0
    while warmup_count < warmup_batches:
        batch = generator.get_batch()
        if batch is not None:
            warmup_count += 1
        else:
            time.sleep(0.01)  # Wait for queue to fill
    
    # Benchmark
    print(f"  Running benchmark...")
    collected = 0
    total_transitions = 0
    
    start_time = time.perf_counter()
    
    while collected < num_batches:
        batch = generator.get_batch()
        if batch is not None:
            collected += 1
            total_transitions += len(batch["reward"])
        else:
            # Queue empty - this shouldn't happen if workers are fast enough
            time.sleep(0.001)
    
    elapsed = time.perf_counter() - start_time
    throughput = total_transitions / elapsed
    
    generator.stop()
    
    print(f"  Batches collected: {collected}")
    print(f"  Total transitions: {total_transitions}")
    print(f"  Elapsed: {elapsed:.2f}s")
    print(f"  Throughput: {throughput:.1f} transitions/sec")
    
    return throughput


def main():
    parser = argparse.ArgumentParser(description="Benchmark trace generation throughput")
    parser.add_argument(
        "--mode",
        choices=["sync", "parallel", "both"],
        default="both",
        help="Benchmark mode",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=-1,
        help="Number of worker processes (-1 = auto)",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=10000,
        help="Number of steps for sync benchmark",
    )
    parser.add_argument(
        "--num-batches",
        type=int,
        default=100,
        help="Number of batches for parallel benchmark",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size for parallel benchmark",
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("RISC-V Trace Generation Benchmark")
    print("=" * 60)
    print()
    
    results = {}
    
    if args.mode in ("sync", "both"):
        results["sync"] = benchmark_sync(args.num_steps)
        print()
    
    if args.mode in ("parallel", "both"):
        results["parallel"] = benchmark_parallel(
            num_workers=args.num_workers,
            num_batches=args.num_batches,
            batch_size=args.batch_size,
        )
        print()
    
    # Summary
    print("=" * 60)
    print("Summary")
    print("=" * 60)
    
    for mode, throughput in results.items():
        status = "PASS" if throughput >= 10000 else "FAIL"
        print(f"  {mode}: {throughput:.1f} transitions/sec [{status}]")
    
    # Check if we hit the target
    target = 10000
    if "parallel" in results:
        if results["parallel"] >= target:
            print(f"\nTarget of {target} transitions/sec ACHIEVED!")
            return 0
        else:
            print(f"\nWARNING: Below target of {target} transitions/sec")
            print("Consider:")
            print("  - Increasing num_workers")
            print("  - Profiling worker bottlenecks")
            print("  - Using faster policy (random vs MLP)")
            return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
