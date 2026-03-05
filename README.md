# cache_sim
A simple simulation of cache hit and miss.
simulation_main() uses 6 different random distributions for generating requests.
plot_sim_results_main(): plots the charts for hits, misses and latency.

## Method
- It uses LRU cache. ie. if there is a miss on an id, update cache and remove the last id out.
- For miss a random 0.5 to 1.5 sec latency is generated to simulate fetch times from elsewhere
- random parts are:
    - Init of cache randomly
    - arrival of request ids
    - random latency on miss
## Data collected per distribution
- count  of hits/miss for cache performance
- count of misses + missed ids
