import { createClient } from 'npm:@supabase/supabase-js@2'

const url = Deno.env.get('SUPABASE_URL')!
const secretKeys = Deno.env.get('SUPABASE_SECRET_KEYS')
const key = secretKeys ? JSON.parse(secretKeys).default : Deno.env.get('SUPABASE_SERVICE_ROLE_KEY')!
const admin = createClient(url, key, { auth: { persistSession: false } })
const encoder = new TextEncoder()

Deno.serve(async request => {
  if (request.method !== 'POST') return new Response('Method not allowed', { status: 405 })
  const token = request.headers.get('Authorization')?.replace(/^Bearer /, '') || ''
  if (token.length < 32 || token.length > 512) return Response.json({ error: 'Invalid device token' }, { status: 401 })
  try {
    const body = await request.json()
    if (typeof body.device_id !== 'string' || !Array.isArray(body.events) || body.events.length > 100)
      return Response.json({ error: 'Invalid payload' }, { status: 400 })
    const digest = await crypto.subtle.digest('SHA-256', encoder.encode(token))
    const tokenHash = Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, '0')).join('')
    const { data, error } = await admin.rpc('device_exchange', {
      p_device_id: body.device_id, p_token_hash: tokenHash,
      p_events: body.events, p_since: body.since || '1970-01-01T00:00:00Z',
      p_since_id: body.since_id || null
    })
    if (error) return Response.json({ error: error.message }, { status: error.code === '42501' ? 401 : 400 })
    return Response.json(data, { headers: { 'Cache-Control': 'no-store' } })
  } catch (error) {
    return Response.json({ error: String(error) }, { status: 400 })
  }
})
