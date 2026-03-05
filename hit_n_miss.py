
import random
from collections import Counter, OrderedDict

import matplotlib.pyplot as plt
import numpy as np
import simpy

# some notes on simulation parameters
# increase CACHE to get more hits
# decrease ID_RANGE to get more hits
# increase sim_time to run longer
# Params
CACHE_SIZE, ID_RANGE = 1000, 10000

# Define arrival time distributions
distributions = {
    "Exponential (λ=10)": lambda: random.expovariate(1.0/5), # 10 requests per second
    "Normal (μ=5, σ=2)": lambda: max(0, random.gauss(mu=5, sigma=2)),
    "Uniform (0.1-5s)": lambda: random.uniform(0.1, 5), # request can come in 0.1 to 5 seconds
    "Fixed (5)": lambda: 5,
    "Lognormal (μ=1.5, σ=0.5)": lambda: random.lognormvariate(mu=1.5, sigma=0.5),
    "Poisson (λ=5)": lambda: np.random.poisson(lam=5), # average requests per event
}

def init_lru_cache():
    """Initialize LRU cache with random IDs"""
    lru_cache = OrderedDict()
    for rid in random.sample(range(ID_RANGE), CACHE_SIZE):
        lru_cache[rid] = True
    return lru_cache

def update_lru_cache(lru_cache, request_id):
    """Update LRU cache with request_id"""
    if request_id in lru_cache:
        lru_cache.move_to_end(request_id)
    else:
        lru_cache[request_id] = True
        if len(lru_cache) > CACHE_SIZE:
            lru_cache.popitem(last=False)

def request_process(env, request_id, lru_cache, stats, data_log, hits_log, misses_log, misses_ids_log):
    if request_id in lru_cache:
        yield env.timeout(1)
        stats["hits"] += 1
        hits_log.append(request_id)  # Track hit IDs
        update_lru_cache(lru_cache, request_id)
    else:
        miss_latency = random.uniform(0.5, 1.5)  # Random latency between 0.5-1.5 seconds
        yield env.timeout(miss_latency)
        stats["misses"] += 1
        misses_log.append(miss_latency)  # Log the miss latency
        misses_ids_log.append((request_id, miss_latency))  # Log miss ID and latency
        update_lru_cache(lru_cache, request_id)

    data_log.append((env.now, stats["hits"], stats["misses"]))


def request_generator(env, lru_cache, stats, data_log, hits_log, misses_log, misses_ids_log, arrival_fn):
    """Generate requests with custom arrival time function"""
    while True:
        target_id = random.randint(0, ID_RANGE - 1)
        env.process(request_process(env, target_id, lru_cache, stats, data_log, hits_log, misses_log, misses_ids_log))
        #yield env.timeout(arrival_fn()), target_id, lru_cache, stats, data_log, hits_log, misses_log))
        yield env.timeout(arrival_fn())

def simulation_runner(arrival_fn, sim_time=500):
    """Run simulation with given arrival function"""
    env = simpy.Environment()
    lru_cache = init_lru_cache()
    stats = {"hits": 0, "misses": 0}
    data_log = []
    hits_log = []
    misses_log = []
    misses_ids_log = []

    env.process(request_generator(env, lru_cache, stats, data_log, hits_log, misses_log, misses_ids_log, arrival_fn))
    env.run(until=sim_time)
    return data_log, hits_log, misses_log, misses_ids_log

def simulation_main():
    results = {}
    hits_data = {}
    misses_data = {}
    misses_ids_data = {}

    print("Running simulations for all distributions...")
    for dist_name, arrival_fn in distributions.items():
        # how long you want to run simulation = sim_time
        data_log, hits_log, misses_log, misses_ids_log = simulation_runner(arrival_fn, sim_time=5000)
        # results just store count of misses/hits
        results[dist_name] = data_log
        hits_data[dist_name] = hits_log
        misses_data[dist_name] = misses_log
        misses_ids_data[dist_name] = misses_ids_log
        avg_miss_latency = sum(misses_log) / len(misses_log) if misses_log else 0
        print(f" Completed {dist_name} with {len(data_log)} data points, {len(hits_log)} hits, {len(misses_log)} misses (avg miss latency: {avg_miss_latency:.3f}s).")



"""
The below part of the code is just for charting purposes. Not part of the main logic
"""
def plot_analysis(results_log, title):
    """Plot cache performance"""
    times, hits, misses = zip(*results_log)

    plt.figure(figsize=(10, 5))
    plt.step(times, misses, label="Cumulative Misses", where='post', color='red')
    plt.step(times, hits, label="Cumulative Hits", where='post', color='green')
    plt.xlabel("Simulation Time")
    plt.ylabel("Count")
    plt.title(title)
    plt.legend()
    plt.grid(True)

def plot_combined_performance(results):
    """Plot all cache performance on one figure"""
    print("Generating combined performance chart with grid layout")
    n = len(results)
    # choose 2 columns when more than one distribution, else 1 column
    ncols = 2 if n > 1 else 1
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(8 * ncols, 4 * nrows))
    axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]

    for idx, (dist_name, data_log) in enumerate(results.items()):
        times, hits, misses = zip(*data_log)
        ax = axes[idx]
        ax.step(times, misses, label="Cumulative Misses", where='post', color='red')
        ax.step(times, hits, label="Cumulative Hits", where='post', color='green')
        ax.set_xlabel("Simulation Time")
        ax.set_ylabel("Count")
        ax.set_title(f"Cache Performance - {dist_name}")
        ax.legend()
        ax.grid(True, alpha=0.3)

    # turn off any unused axes
    for ax in axes[n:]:
        ax.axis('off')

    plt.tight_layout()

def plot_combined_miss_latencies(misses_ids_data):
    """Combine all miss-id latency scatter plots in one figure using grid"""
    print("Generating combined miss-latency chart with grid layout")
    n = len(misses_ids_data)
    ncols = 2 if n > 1 else 1
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(8 * ncols, 4 * nrows))
    axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]

    for idx, (dist_name, misses_ids_log) in enumerate(misses_ids_data.items()):
        ax = axes[idx]
        if misses_ids_log:
            ids, latencies = zip(*misses_ids_log)
            ax.scatter(ids, latencies, alpha=0.5, s=20, color='red')
            ax.axhline(y=1.0, color='black', linestyle='--', linewidth=1, label='Mean (1.0s)')
            ax.legend()
        else:
            ax.text(0.5, 0.5, 'No misses', ha='center', va='center', transform=ax.transAxes)
        ax.set_xlabel("Request ID")
        ax.set_ylabel("Miss Latency (s)")
        ax.set_title(f"{dist_name} - Miss Latencies")
        ax.grid(True, alpha=0.3)

    for ax in axes[n:]:
        ax.axis('off')

    plt.tight_layout()

def plot_combined_hit_ids(hits_data):
    """Combine all hit-ID distribution plots in a grid"""
    print("Generating combined hit-ID distribution chart with grid layout")
    n = len(hits_data)
    ncols = 2 if n > 1 else 1
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(8 * ncols, 4 * nrows))
    axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]

    for idx, (dist_name, hits_log) in enumerate(hits_data.items()):
        ax = axes[idx]
        hit_counts = Counter(hits_log)
        ids = sorted(hit_counts.keys())
        counts = [hit_counts[id] for id in ids]
        ax.bar(ids, counts, width=1, alpha=0.7, color='blue', edgecolor='black')
        ax.set_xlabel("Request ID")
        ax.set_ylabel("Hit Frequency")
        ax.set_title(f"{dist_name} - Hit ID Distribution")
        ax.grid(True, alpha=0.3)
        if len(ids) > 100:
            ax.tick_params(axis='x', rotation=45)

    for ax in axes[n:]:
        ax.axis('off')

    plt.tight_layout()

def plot_hit_ids(hits_log, title):
    """Plot distribution of hit target IDs"""
    hit_counts = Counter(hits_log)

    plt.figure(figsize=(12, 5))
    ids = sorted(hit_counts.keys())
    counts = [hit_counts[id] for id in ids]

    plt.bar(ids, counts, width=1, alpha=0.7, color='blue', edgecolor='black')
    plt.xlabel("Request ID")
    plt.ylabel("Hit Frequency")
    plt.title(f"{title} - Hit ID Distribution")
    plt.grid(True, alpha=0.3)
    if len(ids) > 100:
        plt.xticks(rotation=45)

def plot_miss_latencies(misses_ids_log, title):
    """Plot latency of missed request IDs"""
    plt.figure(figsize=(12, 5))

    if misses_ids_log:
        ids, latencies = zip(*misses_ids_log)
        plt.scatter(ids, latencies, alpha=0.5, s=20, color='red')
        plt.xlabel("Request ID")
        plt.ylabel("Miss Latency (seconds)")
        plt.title(f"{title} - Miss Latencies by ID")
        plt.grid(True, alpha=0.3)
        plt.axhline(y=1.0, color='black', linestyle='--', linewidth=1, label='Mean (1.0s)')
        plt.legend()
    else:
        plt.text(0.5, 0.5, 'No misses recorded', ha='center', va='center', transform=plt.gca().transAxes)
        plt.title(f"{title} - No Miss Data")

def plot_sim_results_main():
    #print("\nGenerating charts...")
    plot_combined_performance(results)
    plot_combined_miss_latencies(misses_ids_data)
    plot_combined_hit_ids(hits_data)
		# if you want separate plots
    """
    #for dist_name, data_log in results.items():
        #plot_miss_latencies(misses_ids_log, f"Missed Ids latency- {dist_name}")
        #plot_analysis(data_log, f"Cache Performance - {dist_name}")
        #plot_hit_ids(hits_data[dist_name], f"{dist_name}")
		"""
    plt.show()

if __name__ == "__main__":

	simulation_main()
	#plot_sim_results_main()
