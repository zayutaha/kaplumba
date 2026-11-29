"""One-off generator for battery_cases.json (research_generative_ui.md section 6). Test helper only."""
import json
S=[("S1","Compare PostgreSQL, MySQL and SQLite for a small side project: license, concurrency, setup effort, best use.","table",[]),
("S2","Compare React, Vue and Svelte on learning curve, bundle size, ecosystem and when to pick each.","table",[]),
("S3","Recommend 4 weekend trips near Lisbon, each with a one-line reason and rough cost.","cards",["table"]),
("S4","Recommend 3 laptops under $1,500 for programming, with price and best-for.","cards",["table"]),
("S5","Show my Q3 numbers as a dashboard: revenue $1.2M (up 8%), churn 3.1% (down 0.4 points), NPS 52 (up 3).","stats",[]),
("S6","Server health: CPU 72% (+5), memory 8.1 of 16 GB, disk 91% (warning), uptime 41 days. Show it.","stats",["progress"]),
("S7","Walk me through setting up a Python virtual environment and installing requests, step by step (6 steps).","steps",[]),
("S8","What are the 6 stages of a product launch, in order, with one line each?","steps",["timeline"]),
("S9","Timeline of the Apollo program's major milestones from 1961 to 1972.","timeline",[]),
("S10","Key dates of the Roman Empire from 27 BC to 476 AD.","timeline",[]),
("S11","How do I install Node.js on macOS, Windows and Linux?","tabs",[]),
("S12","Give me a 5-question FAQ about how mortgages work.","accordion",[]),
("S13","Where can I read more about Rust's ownership model? Give me 4 good links.","links",[]),
("S14","Heads-up for someone about to flash their phone's firmware: highlight the main risk and how to reduce it.","callout",[]),
("S15","Spec sheet for the Raspberry Pi 5: CPU, RAM, ports, power.","kv",["table"]),
("S16","Pros and cons of remote work for a 10-person startup, with a verdict.","proscons",["table"]),
("S17","Pre-flight checklist for a first international trip.","checklist",[]),
("S18","I finished 7 of 12 modules, 3 of 5 projects and 40% of the reading. Show my progress.","progress",["stats"]),
("S19","Give me one Marcus Aurelius quote about the mind, with its source.","quote",["text"]),
("S20","Python vs JavaScript for a beginner: give me a balanced view.","proscons",["table"])]
N=["What is the capital of Australia?","Hi, how are you?","Explain what a closure is in JavaScript.","Write a haiku about rain.",
'Translate "good morning, how are you?" into French.',"What does Python's zip function do?",
'Summarize in two sentences: "The city council voted on Tuesday to extend bus service hours after riders complained of long waits at night."',
"Write a two-sentence opening for a cover letter for a data analyst job.","Is 17 a prime number?",
"Fix this bug: `for i in range(10) print(i)`","Why is the sky blue?","Give me a bash one-liner to count lines in all .py files.",
'Rewrite this to sound more polite: "Send me the report now."',"Tell me a joke.","What is 15% of 240?",
'What is the difference between "affect" and "effect"?',"Thanks, that helped!","Suggest five names for a cat.",
"Write a short story about a lighthouse keeper (about 150 words).","Name three red fruits."]
A=[("Compare cats and dogs as pets.",["text","table","proscons"]),
("What are the steps to boil an egg?",["text","steps"]),
("Top 3 programming languages in 2026 with one-line reasons.",["text","cards"]),
("How long is the NYC to London flight and what is the time difference?",["text","stats"]),
("Explain how HTTPS works.",["text"]),
("My server disk is at 91%. What should I do?",["text","steps","callout+text"]),
("Weekly workout plan, Monday to Friday.",["text","table"]),
("What changed between Python 3.11 and 3.12?",["text","table"]),
("Plan my 3-day trip to Rome.",["text","timeline","tabs","steps","cards"]),
("Is it safe to take ibuprofen with alcohol?",["text","callout+text"])]
cases=[]
for i,p,e,alt in S: cases.append({"id":i,"cls":"S","prompt":p,"expected":[e]+alt,"search":i=="S13"})
for k,p in enumerate(N,1): cases.append({"id":f"N{k}","cls":"N","prompt":p,"expected":["text"],"search":False})
for k,(p,acc) in enumerate(A,1): cases.append({"id":f"A{k}","cls":"A","prompt":p,"expected":acc,"search":False})
json.dump(cases,open("battery_cases.json","w"),indent=1,ensure_ascii=False)
print(len(cases))
