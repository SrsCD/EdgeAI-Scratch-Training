# Stage 9 setup and deployment

## Local operation (PowerShell)

From the repository root, in the existing Python environment:

```powershell
.\.venv\Scripts\python.exe scripts\stage5h_history.py --port 8765
```

Open `http://127.0.0.1:8765/`. The terminal prints an admin token used for clear and settings operations. When you select a protected action, enter that token in the **Local admin access** dialog. The token is kept in browser memory for this page until it is reloaded or rejected; it is sent only in the `X-Edge-Admin-Token` header for protected requests. Start the hybrid detector in another terminal:

```powershell
.\.venv\Scripts\python.exe scripts\stage8_hybrid_demo.py --camera-index 0 --confirmation-seconds 8 --cooldown-seconds 20
```

Recorded video uses source timestamps and can be processed headlessly:

```powershell
.\.venv\Scripts\python.exe scripts\stage8_hybrid_demo.py --input data\demo_videos\robbery_demo.mp4 --no-display
```

Scratch-only webcam logging uses the same confirmation tracker:

```powershell
.\.venv\Scripts\python.exe scripts\stage5g_live_webcam.py --camera-index 0 --confirmation-seconds 8 --cooldown-seconds 20
```

Optional `--miss-tolerance-seconds 1.5` and `--no-show-confirmation-progress` adjust tracking and overlay. Saved device settings supply defaults when these CLI values are omitted; explicit CLI values override them. Model C evaluation and its checkpoint are separate from this platform.

To try **4-second confirmation**, pass `--confirmation-seconds 4` to either detector, or save `4` in the local dashboard's Device settings and restart the detector. The current repository fallback is **8 seconds** when neither a CLI value nor a saved setting exists. Saving the setting changes only that local SQLite database; it is not a repository-wide default change.

## Supabase project

1. Create a Supabase project. Apply `supabase/migrations/202611300001_stage9.sql` with the Supabase SQL editor or `supabase db push` after linking the project.
2. Deploy the device function with `supabase functions deploy device-sync --project-ref YOUR_PROJECT_REF`. `supabase/config.toml` disables platform JWT verification for this function because it validates its own device bearer token. Supabase injects its server-side secret key; never place it in a browser file.
3. Choose a device ID before the first cloud sync. Existing local events are reassigned to the configured ID until cloud acknowledgement occurs. Run `.\.venv\Scripts\python.exe scripts\stage9_register_device.py` and keep the printed token private. In the Supabase SQL editor, register it using the printed hash:

```sql
insert into public.devices(device_id,label) values('YOUR_DEVICE_ID','Main edge camera');
insert into private.device_credentials(device_id,token_sha256)
values('YOUR_DEVICE_ID','THE_PRINTED_SHA256_HASH');
```

4. Create dashboard users in Supabase Auth. Assign their UUIDs in SQL:

```sql
insert into public.user_roles(user_id,role) values('USER_UUID','admin');
```

Valid roles are `viewer`, `reviewer`, and `admin`. Admin can clear logs. Reviewer and admin can save reviews. RLS and RPC checks enforce these rights.
5. Set `EDGEAI_DEVICE_ID`, `EDGEAI_DEVICE_TOKEN`, and `EDGEAI_SYNC_URL` as process environment variables before starting detector/dashboard. Copy `.env.example` as a guide only; the scripts do not automatically load `.env` files. The URL is `https://YOUR_PROJECT.supabase.co/functions/v1/device-sync`.

## Cloud dashboard

Set `SUPABASE_URL` and `SUPABASE_PUBLISHABLE_KEY` in the build environment, then run:

```powershell
.\.venv\Scripts\python.exe scripts\build_cloud_dashboard.py
```

Deploy the generated `dist/` directory to an HTTPS static host. For example, with a Cloudflare account and Wrangler:

```powershell
npx wrangler login
npx wrangler pages project create
npx wrangler pages deploy dist --project-name YOUR_PAGES_PROJECT
```

The CLI prints the actual hosted URL (normally `https://YOUR_PAGES_PROJECT.pages.dev`). The package includes only the **public** publishable key, never a service-role or secret key. Configure the final URL in Supabase Auth URL settings for allowed redirects. No hosted URL is known until you deploy. Login requires an Auth user with a `user_roles` row. See [Cloudflare Pages Direct Upload](https://developers.cloudflare.com/pages/get-started/direct-upload/).

The cloud dashboard queries Supabase PostgreSQL directly with user JWTs under RLS. It does not read local SQLite. Review and clear controls call server-side RPCs. Devices display real `last_sync_at` values from successful authenticated exchanges.

## Verification demonstration

1. Run `python -m unittest discover -s tests -p 'test_stage9_platform.py' -v` in `.venv` for deterministic tracker, migration, local API, offline retry, idempotence, review, and tombstone tests.
2. With cloud variables configured, run `.\.venv\Scripts\python.exe scripts\stage9_sync.py --once`. The local Cloud sync screen should show `online` only after the real endpoint responds. Disable connectivity, generate a sustained event, and observe `failed` while the event remains in SQLite. Restore connectivity and use **Sync now**; check the cloud history for exactly one matching UUID.
3. Mark an event correct locally, sync, and inspect its cloud review history. Mark it uncertain in the cloud, sync again, and inspect the local review history.
4. Clear one selected event while offline. Restore connectivity and sync; verify it disappears from both dashboards and an audit row remains. Repeat with filtered/all scope. The local database file remains intact.

Relevant Supabase docs: [Edge Function secrets](https://supabase.com/docs/guides/functions/secrets), [function authentication](https://supabase.com/docs/guides/functions/auth), and [RLS](https://supabase.com/docs/guides/database/postgres/row-level-security).
