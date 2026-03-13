# Strategy Reason Pipeline

`strategy_reason_pipeline.py` implements the requested flow:

1. Read seeker turns from `en_data_version7.json`.
2. Use seeker text + emotion label as primary inputs.
3. Retrieve auxiliary evidence from COMET and HEAL.
4. Prompt Qwen3-8B to produce:
   - `Reason`
   - `Strategy` (one of the fixed labels)
5. Write per-sample JSONL, log file, and strategy F1 metrics.

## Run

```bash
cd /data2/xqchen/framework
python ./src/startegy/strategy_reason_pipeline.py \
  --data-path /data2/xqchen/framework/data/en_data_version7.json \
  --qwen-path /data2/xqchen/models/Qwen3-8B
```

Optional flags:

- `--limit 200`
- `--disable-thinking`
- `--disable-comet`
- `--disable-heal`

## Outputs

Under defaults:

- Logs: `/data2/xqchen/framework/log/strategy/`
- Outputs: `/data2/xqchen/framework/output/strategy/`
  - `strategy_reason_<timestamp>.jsonl`
  - `strategy_reason_<timestamp>_metrics.json`
  - `strategy_reason_<timestamp>_summary.txt`
