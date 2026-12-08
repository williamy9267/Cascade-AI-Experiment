"""Read-only structural audit of a pinned AgentLogs shard; no fitting or log execution."""
from pathlib import Path
import json
import duckdb

ROOT = Path(__file__).resolve().parent
SHARD = ROOT / 'shard' / 'part_00000_of_00505.parquet'
OUT = ROOT / 'shard_audit.json'
con = duckdb.connect()
con.execute("SET threads=2")
con.execute("SET memory_limit='1GB'")
con.read_parquet(str(SHARD), file_row_number=True).create_view('p')

def query(sql):
    c = con.execute(sql)
    cols = [d[0] for d in c.description]
    return [dict(zip(cols, row)) for row in c.fetchall()]

def one(sql):
    return query(sql)[0]

# Materialize scalars only; large prompt/result/argument text stays in the parquet.
con.execute('''CREATE TEMP TABLE r AS SELECT file_row_number AS file_row,
    session.id AS sid, entry_index AS idx, parsed, raw IS NOT NULL AS has_raw,
    data.created AS ts, data.object AS object, data.role AS role,
    data.model AS model, data.agentId AS agent_id, data.callId AS call_id,
    data.tool_call_id AS tool_id,
    data.toolTelemetry IS NOT NULL AS has_telemetry,
    data.toolTelemetry.event AS telemetry_event,
    data.toolTelemetry.metrics.exit_code AS exit_code,
    data.toolTelemetry.properties.shell_error_category AS shell_error_category,
    data.toolTelemetry.properties.shell_status AS shell_status,
    data.toolTelemetry.properties.executionMode AS execution_mode,
    data.error.code AS error_code, data.modelCall_error AS model_call_error,
    data.truncateResult IS NOT NULL AS has_truncation,
    len(data.choices) AS choice_count
    FROM p''')
con.execute('''CREATE TEMP TABLE episodes AS SELECT sid, count(*) AS n,
    count(DISTINCT idx) AS n_distinct_idx, min(idx) AS min_idx, max(idx) AS max_idx,
    min(file_row) AS first_row, max(file_row) AS last_row,
    count(ts) AS timestamped, count(DISTINCT ts) AS unique_ts,
    min(ts) AS min_ts, max(ts) AS max_ts
    FROM r GROUP BY sid''')

# A choice can have delta and/or full-message representations. Count both explicitly.
con.execute('''CREATE TEMP TABLE call_appearances AS
    SELECT p.session.id AS sid, p.entry_index AS idx, p.data.created AS ts,
      p.data.agentId AS agent_id, 'delta' AS representation,
      t.id AS tool_id, coalesce(t.function_name, t.custom_name) AS tool_name,
      t.type AS tool_type,
      length(c.delta.content) AS display_content_length,
      c.finish_reason AS finish_reason
    FROM p, unnest(p.data.choices) AS choice(c), unnest(c.delta.tool_calls) AS tc(t)
    UNION ALL
    SELECT p.session.id AS sid, p.entry_index AS idx, p.data.created AS ts,
      p.data.agentId AS agent_id, 'message' AS representation,
      t.id AS tool_id, t.function_name AS tool_name, t.type AS tool_type,
      length(c.message.content) AS display_content_length,
      c.finish_reason AS finish_reason
    FROM p, unnest(p.data.choices) AS choice(c), unnest(c.message.tool_calls) AS tc(t)
''')
con.execute('''CREATE TEMP TABLE actions AS SELECT sid, tool_id,
    arg_min(tool_name, idx) AS tool_name,
    min(idx) AS first_idx, max(idx) AS last_idx,
    first(ts ORDER BY idx) AS first_ts, last(ts ORDER BY idx) AS last_ts,
    count(*) AS appearances, count(DISTINCT idx) AS distinct_entry_appearances,
    count(DISTINCT tool_name) AS distinct_names,
    count(DISTINCT agent_id) AS distinct_agent_ids,
    count(*) FILTER (WHERE display_content_length>0) AS content_bearing_appearances,
    count(*) FILTER (WHERE ts IS NOT NULL) AS timestamped_appearances
    FROM call_appearances WHERE tool_id IS NOT NULL GROUP BY sid,tool_id''')
con.execute('''CREATE TEMP TABLE results AS SELECT sid, tool_id,
    count(*) AS result_rows, min(idx) AS first_result_idx, max(idx) AS last_result_idx,
    count(ts) AS result_timestamped,
    count(*) FILTER (WHERE has_telemetry) AS telemetry_rows,
    count(*) FILTER (WHERE exit_code IS NOT NULL AND exit_code<>0) AS nonzero_exit_rows
    FROM r WHERE role='tool' AND tool_id IS NOT NULL GROUP BY sid,tool_id''')
con.execute('''CREATE TEMP VIEW nonsetup AS SELECT * FROM actions
    WHERE tool_name IS DISTINCT FROM 'run_setup' ''')

out = {'source': {'path': str(SHARD), 'bytes': SHARD.stat().st_size,
                 'dataset_release': '1.0-20261008', 'shard_number': 0,
                 'sampling_note': 'First stored shard, not a random or representative sample.'}}
out['rows'] = one('''SELECT count(*) AS total, count(DISTINCT sid) AS sessions,
    count(*) FILTER(WHERE parsed) AS parsed,
    count(*) FILTER(WHERE NOT parsed) AS unparsed,
    count(*) FILTER(WHERE has_raw) AS with_raw,
    count(ts) AS with_created, count(DISTINCT ts) AS distinct_created_global,
    min(ts) AS earliest_created, max(ts) AS latest_created,
    count(*) FILTER(WHERE has_telemetry) AS telemetry_rows,
    count(*) FILTER(WHERE has_truncation) AS truncation_records,
    count(*) FILTER(WHERE agent_id IS NOT NULL) AS with_agent_id,
    count(*) FILTER(WHERE call_id IS NOT NULL) AS with_call_id
    FROM r''')
out['session_continuity'] = one('''SELECT count(*) AS sessions,
    count(*) FILTER(WHERE min_idx=0) AS starting_at_zero,
    count(*) FILTER(WHERE n=n_distinct_idx) AS no_repeated_entry_index,
    count(*) FILTER(WHERE n_distinct_idx=max_idx-min_idx+1) AS contiguous_entry_index,
    count(*) FILTER(WHERE n=last_row-first_row+1) AS contiguous_in_file,
    min(n) AS min_rows, max(n) AS max_rows, avg(n) AS mean_rows,
    median(n) AS median_rows,
    count(*) FILTER(WHERE last_row<(SELECT max(file_row) FROM r) AND min_idx=0
      AND n=n_distinct_idx AND n_distinct_idx=max_idx+1
      AND n=last_row-first_row+1) AS index_complete_before_next_session
    FROM episodes''')
out['file_boundaries'] = query('''SELECT * FROM r WHERE file_row IN
    (SELECT min(file_row) FROM r UNION ALL SELECT max(file_row) FROM r) ORDER BY file_row''')
out['boundary_sessions'] = query('''SELECT * FROM episodes WHERE first_row=0
    OR last_row=(SELECT max(file_row) FROM r) ORDER BY first_row''')
out['record_types'] = query('''SELECT object,role,count(*) AS n,count(ts) AS timestamped,
    count(*) FILTER(WHERE has_telemetry) AS telemetry_rows,
    count(*) FILTER(WHERE tool_id IS NOT NULL) AS with_tool_call_id
    FROM r GROUP BY object,role ORDER BY n DESC''')
out['timestamp_order'] = one('''WITH t AS (SELECT sid,idx,ts,
    lag(ts) OVER(PARTITION BY sid ORDER BY idx) AS previous_ts
    FROM r WHERE ts IS NOT NULL) SELECT
    count(*) FILTER(WHERE ts<previous_ts) AS backward_steps,
    count(DISTINCT sid) FILTER(WHERE ts<previous_ts) AS sessions_with_backward_steps,
    count(*) FILTER(WHERE ts=previous_ts) AS adjacent_equal_steps,
    count(*) FILTER(WHERE ts<>date_trunc('second',ts)) AS subsecond_records FROM t''')
out['backward_examples'] = query('''WITH t AS (SELECT sid,idx,ts,
    lag(ts) OVER(PARTITION BY sid ORDER BY idx) AS previous_ts
    FROM r WHERE ts IS NOT NULL) SELECT * FROM t WHERE ts<previous_ts LIMIT 12''')
out['call_appearances'] = query('''SELECT representation,count(*) AS n,
    count(*) FILTER(WHERE tool_id IS NULL) AS without_tool_id,
    count(*) FILTER(WHERE ts IS NULL) AS without_created
    FROM call_appearances GROUP BY representation''')
out['actions'] = one('''SELECT count(*) AS unique_nonsetup_tool_ids,
    sum(appearances) AS raw_nonsetup_appearances,
    count(*) FILTER(WHERE first_ts IS NOT NULL) AS first_created_present,
    count(*) FILTER(WHERE distinct_names>1) AS tool_ids_with_multiple_names,
    count(*) FILTER(WHERE distinct_agent_ids>1) AS tool_ids_with_multiple_agent_ids,
    count(*) FILTER(WHERE last_ts>first_ts) AS later_display_created,
    count(*) FILTER(WHERE last_ts=first_ts AND appearances>1) AS repeated_same_created,
    count(*) FILTER(WHERE last_ts<first_ts) AS backward_display_created,
    count(*) FILTER(WHERE content_bearing_appearances>0) AS with_content_bearing_display
    FROM nonsetup''')
out['appearance_multiplicity'] = query('''SELECT appearances,count(*) AS unique_actions
    FROM nonsetup GROUP BY appearances ORDER BY appearances''')
out['result_join'] = one('''SELECT count(*) AS action_ids,
    count(*) FILTER(WHERE b.tool_id IS NOT NULL) AS with_result,
    count(*) FILTER(WHERE b.tool_id IS NULL) AS without_result,
    count(*) FILTER(WHERE b.result_rows>1) AS with_multiple_result_rows,
    sum(coalesce(b.result_rows,0)) AS result_rows,
    sum(coalesce(b.result_timestamped,0)) AS result_rows_with_created,
    sum(coalesce(b.telemetry_rows,0)) AS result_rows_with_telemetry,
    count(*) FILTER(WHERE b.first_result_idx<a.first_idx) AS result_before_first_call,
    count(*) FILTER(WHERE b.nonzero_exit_rows>0) AS actions_with_nonzero_exit_telemetry
    FROM nonsetup a LEFT JOIN results b USING(sid,tool_id)''')
out['result_only'] = one('''SELECT count(*) AS unique_result_ids_without_action,
    sum(result_rows) AS rows FROM results b
    LEFT JOIN actions a USING(sid,tool_id) WHERE a.tool_id IS NULL''')
out['action_start_ties'] = one('''WITH g AS(SELECT sid,first_ts,count(*) AS n
    FROM nonsetup WHERE first_ts IS NOT NULL GROUP BY sid,first_ts)
    SELECT count(*) AS unique_session_timestamps,
    count(*) FILTER(WHERE n>1) AS tied_groups,
    sum(n) FILTER(WHERE n>1) AS actions_in_tied_groups,max(n) AS max_tie_size FROM g''')
out['action_display_delays_seconds'] = one('''SELECT
    count(*) FILTER(WHERE last_ts IS NOT NULL AND first_ts IS NOT NULL) AS with_both,
    median(epoch(last_ts-first_ts)) AS median,
    quantile_cont(epoch(last_ts-first_ts),0.95) AS p95,
    min(epoch(last_ts-first_ts)) AS min,max(epoch(last_ts-first_ts)) AS max
    FROM nonsetup WHERE appearances>1''')
out['tools'] = query('''SELECT tool_name,count(*) AS actions,
    sum(appearances) AS appearances FROM nonsetup
    GROUP BY tool_name ORDER BY actions DESC''')
out['models'] = query('''SELECT model,count(*) AS rows,count(DISTINCT sid) AS sessions
    FROM r GROUP BY model ORDER BY rows DESC''')
out['telemetry_events'] = query('''SELECT telemetry_event,count(*) AS rows,
    count(ts) AS timestamped FROM r WHERE has_telemetry
    GROUP BY telemetry_event ORDER BY rows DESC''')
out['shell_exit_telemetry'] = query('''SELECT exit_code,shell_error_category,count(*) AS rows,
    count(DISTINCT sid) AS sessions FROM r
    WHERE exit_code IS NOT NULL OR shell_error_category IS NOT NULL
    GROUP BY exit_code,shell_error_category ORDER BY rows DESC''')
out['errors'] = query('''SELECT error_code,count(*) AS rows,count(DISTINCT sid) AS sessions
    FROM r WHERE error_code IS NOT NULL GROUP BY error_code ORDER BY rows DESC''')
out['interpretation_limits'] = [
    'Entry-index continuity establishes stored sequence continuity, not completeness of original agent logging.',
    'The final shard session may continue in the next shard; treat its right boundary as unknown.',
    'One action is provisionally operationalized as one non-null (session.id, tool ID). Only run_setup is excluded; run_custom_setup_step remains included.',
    'Tool-name conflicts, result-before-call cases, and tool IDs lacking a role=tool result require schema-specific reconciliation before event modeling.',
    'First/last created fields are request/display proxies, not validated ground-truth execution times.',
    'Parallel tools and second-resolution clocks create genuine timestamp ties.',
    'A nonzero tool exit is not necessarily an AI mistake, safety violation, or distinct root incident.',
    'Rows, repeated tool displays, and telemetry must not be independently counted as risk events.',
    'No Hawkes model has been fitted and no self-excitation has been inferred.'
]
OUT.write_text(json.dumps(out,indent=2,default=str)+'\n')
print(json.dumps({k:out[k] for k in ['rows','session_continuity','timestamp_order','actions','result_join','action_start_ties']},indent=2,default=str))
print('Saved',OUT)
