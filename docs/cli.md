# Command line

`multi-crane-rl --help` lists the subcommands. Use
`multi-crane-rl <command> --help` for that command's options.

| Command | Purpose |
| --- | --- |
| `demo` | Show one heuristic episode and its text schedule. |
| `baselines` | Compare heuristic policies over a seed range. |
| `train` | Train a MAPPO policy and save a checkpoint. |
| `evaluate` | Compare a checkpoint against baseline policies on selected seeds. |
| `curriculum` | Train across increasing scenario sizes. |
| `repeat` | Repeat validation over seed groups. |
| `sweep` | Compare reward coefficient settings. |
| `compare` | Summarize an existing browser-light and PyTorch comparison. |
| `config` | Show the default configuration or write it to a file. |

## Examples

```sh
multi-crane-rl config --set num_lifts=6
multi-crane-rl demo --set num_lifts=6 --policy nearest --seed 101
multi-crane-rl baselines --seed-start 101 --seed-count 3
```

Use `--config FILE` to load YAML and repeat `--set KEY=VALUE` to override
individual settings on commands that accept scenario configuration. Dotted
keys address nested settings, for example `--set reward.p_move=-0.05`.
