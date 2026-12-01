const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

class Element {
  constructor(tag='div') {this.tag=tag;this.children=[];this.listeners=new Map();this.style={};this.dataset={};this.classList={toggle(){},add(){},remove(){}};this.value='';this.checked=false;this.textContent='';this.elements={};}
  append(...children){this.children.push(...children)}
  replaceChildren(...children){this.children=[...children]}
  addEventListener(name,handler){this.listeners.set(name,handler)}
  removeEventListener(name,handler){if(this.listeners.get(name)===handler)this.listeners.delete(name)}
  dispatch(name,extra={}){const handler=this.listeners.get(name);if(!handler)throw Error(`Missing ${name} handler on ${this.tag}`);return handler({preventDefault(){},target:this,...extra})}
  setAttribute(){} focus(){} showModal(){this.open=true} close(){this.open=false}
}

test('Select → Clear Selected → token dialog → confirm sends header and removes event', async()=>{
  const elements=new Map();
  const get=selector=>{if(!elements.has(selector))elements.set(selector,new Element(selector));return elements.get(selector)};
  const settings=get('#settings-form');
  settings.elements={device_id:new Element('input'),confirmation_seconds:new Element('input'),cooldown_seconds:new Element('input')};
  const classFilter=get('#filters select[name="class"]');
  const input=get('#admin-token-input');
  const event={event_id:'fcb3818a-8a10-4c5c-8ef9-1ae2102c2ba0',timestamp_utc:'2026-11-30T10:00:00Z',class_id:0,class_name:'person',confidence:.9,source_id:'test',device_id:'test-device',review_status:'pending',sync_status:'pending'};
  let visible=[event],request=null,verification=null,confirmCount=0;
  const fetch=async(path,options)=>{
    if(path==='/api/state')return {ok:true,status:200,json:async()=>({events:visible,settings:{device_id:'test-device',confirmation_seconds:8,cooldown_seconds:20},sync:{connectivity:'not configured',pending:visible.length,failed:0,conflicts:0,configured:false},failed_items:[],database:'temporary-test'})};
    if(path==='/api/admin/verify'){verification=options;return {ok:true,status:200,json:async()=>({verified:true})}}
    if(path==='/api/delete'){request={path,options};visible=[];return {ok:true,status:200,json:async()=>({deleted:1})}}
    throw Error(`Unexpected request ${path}`);
  };
  const document={querySelector:get,querySelectorAll:()=>[],createElement:tag=>new Element(tag),createTextNode:text=>Object.assign(new Element('text'),{textContent:text})};
  const context={window:{},document,fetch,Node:Element,FormData:class{get(){return ''}},AbortController,setTimeout,clearTimeout,confirm:message=>{confirmCount++;assert.match(message,/Clear 1 selected event/);return true},console};
  context.window=context;
  vm.runInNewContext(fs.readFileSync(require.resolve('../dashboard/dashboard.js'),'utf8'),context,{filename:'dashboard.js'});
  await new Promise(resolve=>setImmediate(resolve));
  assert.match(get('#event-count').textContent,/1 matching events/);
  get('#select-page').checked=true;
  get('#select-page').dispatch('change');
  const clearing=get('#clear-selected').dispatch('click');
  assert.equal(get('#admin-dialog').open,true);
  input.value='  valid-test-token  ';
  await get('#admin-form').dispatch('submit');
  await clearing;
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(confirmCount,1);
  assert.equal(request.path,'/api/delete');
  assert.equal(verification.headers['X-Edge-Admin-Token'],'valid-test-token');
  assert.equal(request.options.headers['X-Edge-Admin-Token'],'valid-test-token');
  assert.equal(request.options.headers['X-Edge-Local'],'1');
  assert.deepEqual(JSON.parse(request.options.body).event_ids,[event.event_id]);
  assert.equal(visible.length,0);
  assert.match(get('#recent-events').children[0].textContent,/No events yet/);
});
