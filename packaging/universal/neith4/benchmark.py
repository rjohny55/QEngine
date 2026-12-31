import urllib.request as u,json,time,ast
ps=['Ответь только числом. Сколько будет 17 умножить на 23?','Return exactly a JSON object with keys "name" set to "Paris" and "count" set to 3. No markdown.', 'Write only Python code for a function square(n) returning n squared. No explanations.', 'Напиши подробный рассказ о поездке на Алтай на русском языке, не менее 600 слов.','Show a complete Python script with type hints, documentation and tests to parse and validate an Apache log file.','Return only a JSON array with 150 different recipes, each with a title, ingredients and cooking time.', 'Дай подробное объяснение, как устроена библиотека, на примере небольшого города. Напиши не менее 700 слов.', 'Write a complete minimal Python HTTP server supporting byte ranges. Include tests and extensive documentation.', 'Emit a JSON array with 130 cities and fields name, country, population and region.']
import os
tests=ps[:3]+[ps[3],ps[6],'Напиши рассказ о встрече двух друзей на вокзале в Казани. С диалогами, объём от 700 слов.', 'Расскажи о том, как проходит день геолога в экспедиции. Напиши не менее 700 слов на русском языке.']
if os.getenv('DP_TEST')!='probe':
 tests += ['Напиши по-русски историю о смотрителе маяка, который получил странное письмо. Не менее 800 слов.', 'Подробно объясни по-русски, как работает спутниковая навигация. Не менее 800 слов.', 'Напиши уютный рассказ от лица хозяйки маленькой пекарни. Не менее 700 слов.', 'B. '+' В городе открылся новый музей истории и культуры.'*3260+ps[3],ps[4],ps[5]]
A="Я веду журнал полярной станции «Белый Порог». Условный код станции ПОЛЮС-54271. Напиши подробную дневниковую запись о первом осеннем шторме. Упоминай станцию, радистку Варю и вездеход «Кедр». Начни с кода. Не менее 700 слов."
B="Я веду дневник реставрационной мастерской «Тихая медь». Код мастерской БРОНЗА-81369. Напиши подробный рассказ о восстановлении старинных часов. Упоминай мастера Бориса и ученицу Инну. Начни с кода. Не менее 700 слов."
if os.getenv('DP_TEST')!='probe':tests += [A,B,"Начни с кода из моего первого сообщения и продолжи журнал на следующий день. Сохрани имена и названия. Подробно расскажи о поиске пропавшего прибора. Не менее 700 слов.","Начни с кода из моего первого сообщения и продолжи дневник на следующий день. Сохрани имена и названия. Подробно расскажи об обнаружении тайника. Не менее 700 слов."]
answers=[]
for i,p in enumerate(tests):
 messages=[dict(role='user',content=p)]
 if i>=15:messages=[dict(role='user',content=tests[i-2]),dict(role='assistant',content=answers[i-2])]+messages
 req=u.Request('http://127.0.0.1:8001/v1/chat/completions',data=json.dumps(dict(model='muse',messages=messages,max_tokens=512,temperature=0,seed=42)).encode(),headers={'Content-Type':'application/json'})
 t=time.monotonic()
 with u.urlopen(req,timeout=100) as r:x=json.load(r)
 dt=time.monotonic()-t
 m=x['choices'][0]['message']['content'];n=x['usage']['completion_tokens']
 answers.append(m)
 txt=m.strip().removeprefix('```python').removeprefix('```json').removesuffix('```').strip()
 ok=None
 try:
  if i==0:ok=txt=='391'
  if i==1:ok=json.loads(txt)==dict(name='Paris',count=3)
  if i==2:ok=any(isinstance(a,ast.FunctionDef) and a.name=='square' for a in ast.parse(txt).body)
 except Exception:ok=False
 print(json.dumps(dict(prompt=x["usage"]["prompt_tokens"],i=i,t=dt,n=n,speed=n/dt,ok=ok,reason=x['choices'][0]['finish_reason'],text=m),ensure_ascii=False),flush=True)
