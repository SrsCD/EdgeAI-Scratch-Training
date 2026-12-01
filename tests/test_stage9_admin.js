const {test} = require('node:test');
const assert = require('node:assert/strict');
const {createAdminClient,summarizeEvents} = require('../dashboard/dashboard.js');

test('protected requests require and transmit the exact admin header', async () => {
  const calls=[];
  const client=createAdminClient(async (path,options)=>{
    calls.push({path,options});
    return {ok:true,status:200,json:async()=>({saved:true})};
  });
  await assert.rejects(client.request('/api/delete','POST',{event_ids:[]}),/Admin token required/);
  assert.equal(calls.length,0);
  client.setToken('  test-admin-token  ');
  for(const path of ['/api/admin/verify','/api/delete','/api/settings','/api/maintenance']){
    await client.request(path,'POST',{});
    assert.equal(calls.at(-1).options.headers['X-Edge-Admin-Token'],'test-admin-token');
    assert.equal(calls.at(-1).options.headers['X-Edge-Local'],'1');
  }
  await client.request('/api/state');
  assert.equal(calls.at(-1).options.headers['X-Edge-Admin-Token'],undefined);
  assert.equal(client.hasToken(),true);
});

test('rejected token is cleared; ordinary refresh does not clear it', async () => {
  let rejected=false;
  const client=createAdminClient(async()=>({ok:!rejected,status:rejected?403:200,
    json:async()=>rejected?{error:'Admin token required'}:{events:[]}}));
  client.setToken('valid-for-session');
  await client.request('/api/state');
  assert.equal(client.hasToken(),true);
  rejected=true;
  await assert.rejects(client.request('/api/settings','POST',{}),/Admin token required/);
  assert.equal(client.hasToken(),false);
});

test('overview derives counts, history, classes and recent events from records', () => {
  const rows=[
    {event_id:'one',timestamp_utc:'2026-11-29T10:00:00Z',class_name:'person',review_status:'correct',sync_status:'synced'},
    {event_id:'two',timestamp_utc:'2026-11-29T12:00:00Z',class_name:'person',review_status:'pending',sync_status:'pending'},
    {event_id:'three',timestamp_utc:'2026-11-30T12:00:00Z',class_name:'pistol',review_status:'false_positive',sync_status:'synced'}
  ];
  const result=summarizeEvents(rows);
  assert.equal(result.total,3);
  assert.deepEqual(result.review,{pending:1,correct:1,false_positive:1,uncertain:0});
  assert.equal(result.pendingSync,1);
  assert.equal(result.classes.person,2);
  assert.equal(result.classes.pistol,1);
  assert.deepEqual(result.days,[['2026-11-29',2],['2026-11-30',1]]);
  assert.deepEqual(result.recent.map(r=>r.event_id),['one','two','three']);
  const empty=summarizeEvents([]);
  assert.equal(empty.total,0);
  assert.deepEqual(empty.days,[]);
  assert.deepEqual(empty.recent,[]);
});
