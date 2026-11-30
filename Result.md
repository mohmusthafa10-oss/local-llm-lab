python demo.py 

1) classify -> cheap tier, primary:
INFO served_by=anthropic model=claude-haiku-5-5 task=classify tier=cheap fallback=False latency=0.20s
   [anthropic/claude-haiku-5-5] mock reply

2) reason -> capable tier, primary:
INFO served_by=anthropic model=claude-sonnet-5-5 task=reason tier=capable fallback=False latency=0.20s
   [anthropic/claude-sonnet-5-5] mock reply

3) primary rate-limited -> falls back to secondary:
WARNING primary failed ([anthropic] simulated outage); retrying once on openai
INFO served_by=openai model=gpt-5-mini task=extract tier=cheap fallback=True latency=0.20s
   [openai/gpt-5-mini] mock reply

Ledger written to demo_ledger.csv:
timestamp_utc,task,tier,provider,model,input_tokens,output_tokens,cost_usd,latency_s,stop_reason,fallback_used
2026-11-30T05:00:18+00:00,classify,cheap,anthropic,claude-haiku-5-5,40,12,0.000010,0.200,end,False
2026-11-30T05:00:18+00:00,reason,capable,anthropic,claude-sonnet-5-5,40,12,0.000200,0.200,end,False
2026-11-30T05:00:18+00:00,extract,cheap,openai,gpt-5-mini,40,12,0.000034,0.200,end,True