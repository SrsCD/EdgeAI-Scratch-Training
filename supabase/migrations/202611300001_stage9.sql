-- Stage 9. Apply to a dedicated Supabase project before registering devices.
create schema if not exists private;
create table if not exists public.devices (
  device_id text primary key, label text not null, enabled boolean not null default true,
  last_sync_at timestamptz, created_at timestamptz not null default now()
);
create table if not exists private.device_credentials (
  device_id text primary key references public.devices(device_id),
  token_sha256 text not null check (length(token_sha256)=64),
  created_at timestamptz not null default now()
);
create table if not exists public.user_roles (
  user_id uuid primary key references auth.users(id) on delete cascade,
  role text not null check (role in ('viewer','reviewer','admin'))
);
create table if not exists public.events (
  event_id uuid primary key, device_id text not null references public.devices(device_id),
  timestamp_utc timestamptz not null, class_id integer not null check (class_id between 0 and 5),
  class_name text not null, confidence double precision not null check (confidence between 0 and 1),
  x1 double precision not null, y1 double precision not null,
  x2 double precision not null, y2 double precision not null,
  source_id text not null, checkpoint_id text not null, model_source text not null,
  confirmation_seconds double precision not null check (confirmation_seconds >= 0),
  review_status text not null default 'pending' check (review_status in ('pending','correct','false_positive','uncertain')),
  reviewer_id text, reviewed_at timestamptz, corrected_class text, review_notes text,
  review_version integer not null default 0,
  deleted_at timestamptz, local_version integer not null default 1,
  created_at timestamptz not null default now(), updated_at timestamptz not null default now()
);
create index if not exists events_device_updated on public.events(device_id,updated_at,event_id);
create index if not exists events_time on public.events(timestamp_utc desc) where deleted_at is null;
create index if not exists events_review on public.events(review_status) where deleted_at is null;
create table if not exists public.review_history (
  review_id uuid primary key, event_id uuid not null references public.events(event_id),
  review_version integer not null, review_status text not null,
  reviewer_id text not null, reviewed_at timestamptz not null,
  corrected_class text, notes text, origin text not null,
  unique(event_id,review_version)
);
create index if not exists review_history_event on public.review_history(event_id,review_version);
create table if not exists public.admin_audit (
  audit_id uuid primary key default gen_random_uuid(), action text not null,
  event_id uuid not null, actor text not null, timestamp_utc timestamptz not null default now(), detail text
);

alter table public.devices enable row level security;
alter table public.user_roles enable row level security;
alter table public.events enable row level security;
alter table public.review_history enable row level security;
alter table public.admin_audit enable row level security;
revoke all on public.devices,public.user_roles,public.events,public.review_history,public.admin_audit from anon,authenticated;
grant select on public.devices,public.events,public.review_history to authenticated;
grant select on public.user_roles to authenticated;
grant select on public.admin_audit to authenticated;

create or replace function private.has_role(allowed text[]) returns boolean
language sql stable security definer set search_path = '' as $$
  select exists(select 1 from public.user_roles where user_id=(select auth.uid()) and role=any(allowed));
$$;
revoke all on function private.has_role(text[]) from public;
grant usage on schema private to authenticated,service_role;
grant execute on function private.has_role(text[]) to authenticated;
create policy devices_read on public.devices for select to authenticated using (private.has_role(array['viewer','reviewer','admin']));
create policy roles_self on public.user_roles for select to authenticated using (user_id=(select auth.uid()));
create policy events_read on public.events for select to authenticated using (private.has_role(array['viewer','reviewer','admin']));
create policy reviews_read on public.review_history for select to authenticated using (private.has_role(array['viewer','reviewer','admin']));
create policy audit_admin on public.admin_audit for select to authenticated using (private.has_role(array['admin']));

-- Browser users cannot update tables directly; these RPCs enforce roles and versions.
create or replace function public.submit_review(p_event_id uuid,p_expected_version integer,
 p_status text,p_corrected_class text default null,p_notes text default null)
returns public.events language plpgsql security definer set search_path = '' as $$
declare v public.events; actor text;
begin
 if not private.has_role(array['reviewer','admin']) then raise exception 'Not authorized' using errcode='42501'; end if;
 if p_status not in ('correct','false_positive','uncertain') then raise exception 'Invalid status'; end if;
 if p_corrected_class is not null and p_corrected_class not in ('person','helmet','safety_vest','backpack','knife','pistol') then raise exception 'Invalid class'; end if;
 select * into v from public.events where event_id=p_event_id and deleted_at is null for update;
 if not found then raise exception 'Event not found'; end if;
 if v.review_version <> p_expected_version then raise exception 'Review conflict: reload event' using errcode='40001'; end if;
 actor := (select auth.uid())::text;
 update public.events set review_status=p_status,reviewer_id=actor,reviewed_at=now(),
  corrected_class=p_corrected_class,review_notes=p_notes,review_version=review_version+1,updated_at=now()
  where event_id=p_event_id returning * into v;
 insert into public.review_history(review_id,event_id,review_version,review_status,reviewer_id,reviewed_at,corrected_class,notes,origin)
 values(gen_random_uuid(),v.event_id,v.review_version,p_status,actor,v.reviewed_at,p_corrected_class,p_notes,'cloud');
 return v;
end; $$;
revoke all on function public.submit_review(uuid,integer,text,text,text) from public;
grant execute on function public.submit_review(uuid,integer,text,text,text) to authenticated;

create or replace function public.clear_events(p_ids uuid[] default null)
returns integer language plpgsql security definer set search_path = '' as $$
declare v_id uuid; n integer := 0;
begin
 if not private.has_role(array['admin']) then raise exception 'Admin role required' using errcode='42501'; end if;
 for v_id in select event_id from public.events where deleted_at is null and (p_ids is null or event_id=any(p_ids)) for update loop
  update public.events set deleted_at=now(),updated_at=now() where event_id=v_id;
  insert into public.admin_audit(action,event_id,actor,detail) values('cloud_delete',v_id,(select auth.uid())::text,null);
  n := n+1;
 end loop;
 return n;
end; $$;
revoke all on function public.clear_events(uuid[]) from public;
grant execute on function public.clear_events(uuid[]) to authenticated;

-- Called only by the Edge Function with the server-side service credential.
create or replace function public.device_exchange(p_device_id text,p_token_hash text,p_events jsonb,p_since timestamptz,p_since_id uuid default null)
returns jsonb language plpgsql security definer set search_path = '' as $$
declare item jsonb; v public.events; ack jsonb := '[]'::jsonb; changes jsonb; cutoff timestamptz := clock_timestamp();
 more boolean; cursor_time timestamptz; cursor_id uuid;
begin
 -- EXECUTE is granted only to service_role; the device token is checked below.
 if not exists(select 1 from public.devices d join private.device_credentials c using(device_id)
  where d.device_id=p_device_id and d.enabled and c.token_sha256=p_token_hash) then
  raise exception 'Invalid device credential' using errcode='42501';
 end if;
 if jsonb_typeof(p_events) <> 'array' or jsonb_array_length(p_events)>100 then raise exception 'Invalid batch'; end if;
 for item in select value from jsonb_array_elements(p_events) loop
  if item->>'device_id' <> p_device_id then raise exception 'Device mismatch' using errcode='42501'; end if;
  insert into public.events(event_id,device_id,timestamp_utc,class_id,class_name,confidence,x1,y1,x2,y2,
   source_id,checkpoint_id,model_source,confirmation_seconds,local_version)
  values((item->>'event_id')::uuid,p_device_id,(item->>'timestamp_utc')::timestamptz,
   (item->>'class_id')::integer,item->>'class_name',(item->>'confidence')::double precision,
   (item->>'x1')::double precision,(item->>'y1')::double precision,
   (item->>'x2')::double precision,(item->>'y2')::double precision,
   item->>'source_id',item->>'checkpoint_id',item->>'model_source',
   (item->>'confirmation_seconds')::double precision,(item->>'local_version')::integer)
  on conflict(event_id) do nothing;
  select * into v from public.events where event_id=(item->>'event_id')::uuid for update;
  if v.device_id <> p_device_id then raise exception 'Event belongs to another device' using errcode='42501'; end if;
  if item->>'deleted_at' is not null and v.deleted_at is null then
   update public.events set deleted_at=(item->>'deleted_at')::timestamptz,
    local_version=greatest(local_version,(item->>'local_version')::integer),updated_at=now()
    where event_id=v.event_id returning * into v;
   insert into public.admin_audit(action,event_id,actor,detail) values('device_delete',v.event_id,p_device_id,null);
  end if;
  if (item->>'review_dirty')::integer = 1 and v.deleted_at is null then
   if exists(select 1 from public.review_history where review_id=(item->>'review_id')::uuid) then
    null; -- Timed-out request was already committed.
   elsif v.review_version <> (item->>'cloud_review_version')::integer then
    ack := ack || jsonb_build_array(jsonb_build_object('event_id',v.event_id,'conflict',true,
     'review_version',v.review_version,'remote',to_jsonb(v) || jsonb_build_object('reviews',
     coalesce((select jsonb_agg(to_jsonb(h) order by h.review_version) from public.review_history h
       where h.event_id=v.event_id),'[]'::jsonb))));
    continue;
   else
    update public.events set review_status=item->>'review_status',reviewer_id=item->>'reviewer_id',
     reviewed_at=(item->>'reviewed_at')::timestamptz,corrected_class=item->>'corrected_class',
     review_notes=item->>'review_notes',review_version=review_version+1,updated_at=now()
     where event_id=v.event_id returning * into v;
    insert into public.review_history(review_id,event_id,review_version,review_status,reviewer_id,reviewed_at,corrected_class,notes,origin)
    values((item->>'review_id')::uuid,v.event_id,v.review_version,v.review_status,v.reviewer_id,v.reviewed_at,v.corrected_class,v.review_notes,'device');
   end if;
  end if;
  ack := ack || jsonb_build_array(jsonb_build_object('event_id',v.event_id,'review_version',v.review_version));
 end loop;
 update public.devices set last_sync_at=now() where device_id=p_device_id;
 select coalesce(jsonb_agg(to_jsonb(x) || jsonb_build_object('reviews',
  coalesce((select jsonb_agg(to_jsonb(h) order by h.review_version) from public.review_history h where h.event_id=x.event_id),'[]'::jsonb))
  order by x.updated_at,x.event_id),'[]'::jsonb)
  into changes from (select * from public.events where device_id=p_device_id
  and (updated_at>p_since or (updated_at=p_since and (p_since_id is null or event_id>p_since_id)))
  order by updated_at,event_id limit 500) x;
 more := jsonb_array_length(changes)=500;
 if more then
  cursor_time := (changes->499->>'updated_at')::timestamptz;
  cursor_id := (changes->499->>'event_id')::uuid;
 end if;
 return jsonb_build_object('acks',ack,'changes',changes,'server_time',
  case when more then cursor_time else cutoff end,'server_id',cursor_id);
end; $$;
revoke all on function public.device_exchange(text,text,jsonb,timestamptz,uuid) from public,anon,authenticated;
grant execute on function public.device_exchange(text,text,jsonb,timestamptz,uuid) to service_role;
