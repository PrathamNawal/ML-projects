-- Creator Momentum: prediction history (Supabase / Postgres).
-- Tables live in the private `cm` schema, which is NOT exposed through the Supabase API.
-- The service reaches them only through the four SECURITY DEFINER functions below,
-- each of which requires the shared token stored in cm.settings('api_token').
-- The token value is inserted out-of-band (never committed):
--   insert into cm.settings(key, value) values ('api_token', '<CM_DB_TOKEN>');

create schema if not exists cm;
revoke all on schema cm from public, anon, authenticated;

create table if not exists cm.settings (
  key   text primary key,
  value text not null
);
alter table cm.settings enable row level security;
insert into cm.settings(key, value) values ('history_days', '30') on conflict (key) do nothing;

create table if not exists cm.predictions (
  id                        bigint generated always as identity primary key,
  created_at                timestamptz not null default now(),
  tool                      text not null,
  video_id                  text,
  title                     text,
  channel                   text,
  category                  text,
  published_at              timestamptz,
  age_hours                 real,
  current_views             bigint,
  predicted_views_day7      bigint,
  range_low                 bigint,
  range_high                bigint,
  breakout_score            real,
  verdict                   text,
  channel_avg_views         bigint,
  model_version             text,
  data_source               text,
  actual_views_day7         bigint,
  actual_observed_age_hours real,
  actual_method             text,          -- 'observed' (156-216h) or 'interpolated'
  outcome_status            text not null default 'pending'
                            check (outcome_status in ('pending', 'resolved', 'unavailable', 'n/a')),
  resolved_at               timestamptz
);
alter table cm.predictions enable row level security;
create index if not exists predictions_created_idx on cm.predictions (created_at desc);
create index if not exists predictions_due_idx on cm.predictions (outcome_status, published_at);
create index if not exists predictions_video_idx on cm.predictions (video_id);

create or replace function cm.check_token(p_token text) returns void
language plpgsql security definer set search_path = cm, pg_temp as $$
begin
  if p_token is null or not exists (select 1 from cm.settings where key = 'api_token' and value = p_token) then
    raise exception 'invalid token' using errcode = '28000';
  end if;
end $$;
revoke all on function cm.check_token(text) from public, anon, authenticated;

-- Insert forecasts; also enforces the rolling retention window.
create or replace function public.cm_log_predictions(p_token text, p_rows jsonb) returns integer
language plpgsql security definer set search_path = cm, pg_temp as $$
declare n integer;
begin
  perform cm.check_token(p_token);
  delete from cm.predictions
   where created_at < now() - make_interval(days => coalesce(
     (select value::int from cm.settings where key = 'history_days'), 30));
  insert into cm.predictions (tool, video_id, title, channel, category, published_at, age_hours, current_views,
                              predicted_views_day7, range_low, range_high, breakout_score, verdict,
                              channel_avg_views, model_version, data_source, outcome_status)
  select r.tool, r.video_id, r.title, r.channel, r.category, r.published_at, r.age_hours, r.current_views,
         r.predicted_views_day7, r.range_low, r.range_high, r.breakout_score, r.verdict,
         r.channel_avg_views, r.model_version, r.data_source,
         case when r.video_id is null then 'n/a' else 'pending' end
    from jsonb_to_recordset(p_rows) as r(tool text, video_id text, title text, channel text, category text,
         published_at timestamptz, age_hours real, current_views bigint, predicted_views_day7 bigint,
         range_low bigint, range_high bigint, breakout_score real, verdict text, channel_avg_views bigint,
         model_version text, data_source text);
  get diagnostics n = row_count;
  return n;
end $$;

-- Recent history, newest first.
create or replace function public.cm_history(p_token text, p_days integer default 30,
                                             p_video_id text default null, p_limit integer default 200)
returns jsonb
language plpgsql security definer set search_path = cm, pg_temp as $$
declare out jsonb;
begin
  perform cm.check_token(p_token);
  select coalesce(jsonb_agg(to_jsonb(p) order by p.created_at desc), '[]'::jsonb) into out
    from (select * from cm.predictions
           where created_at >= now() - make_interval(days => greatest(p_days, 1))
             and (p_video_id is null or video_id = p_video_id)
           order by created_at desc
           limit least(greatest(p_limit, 1), 1000)) p;
  return out;
end $$;

-- Predictions whose video has passed day 7 but has no recorded outcome yet.
create or replace function public.cm_due_outcomes(p_token text, p_limit integer default 50) returns jsonb
language plpgsql security definer set search_path = cm, pg_temp as $$
declare out jsonb;
begin
  perform cm.check_token(p_token);
  select coalesce(jsonb_agg(to_jsonb(d)), '[]'::jsonb) into out
    from (select id, video_id, published_at, age_hours, current_views from cm.predictions
           where outcome_status = 'pending' and video_id is not null
             and published_at <= now() - interval '168 hours'
           order by published_at
           limit least(greatest(p_limit, 1), 500)) d;
  return out;
end $$;

create or replace function public.cm_set_outcomes(p_token text, p_rows jsonb) returns integer
language plpgsql security definer set search_path = cm, pg_temp as $$
declare n integer;
begin
  perform cm.check_token(p_token);
  update cm.predictions p
     set actual_views_day7 = r.actual_views_day7,
         actual_observed_age_hours = r.actual_observed_age_hours,
         actual_method = r.actual_method,
         outcome_status = r.outcome_status,
         resolved_at = now()
    from jsonb_to_recordset(p_rows) as r(id bigint, actual_views_day7 bigint, actual_observed_age_hours real,
                                         actual_method text, outcome_status text)
   where p.id = r.id and p.outcome_status = 'pending';
  get diagnostics n = row_count;
  return n;
end $$;

revoke all on function public.cm_log_predictions(text, jsonb) from public;
revoke all on function public.cm_history(text, integer, text, integer) from public;
revoke all on function public.cm_due_outcomes(text, integer) from public;
revoke all on function public.cm_set_outcomes(text, jsonb) from public;
grant execute on function public.cm_log_predictions(text, jsonb) to anon;
grant execute on function public.cm_history(text, integer, text, integer) to anon;
grant execute on function public.cm_due_outcomes(text, integer) to anon;
grant execute on function public.cm_set_outcomes(text, jsonb) to anon;

-- Note: the Supabase security advisor reports "anon can execute SECURITY DEFINER function"
-- for the four cm_* functions. That is intentional: each one rejects calls without the
-- shared token, and the tables themselves are unreachable through the API.
