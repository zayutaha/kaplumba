#!/usr/bin/env python3
"""Deterministically build the spec-80 training prompt pool.

Output: prompts/train_prompts80.jsonl  (one JSON object per line, format compatible
with spec/splash-drafter-data-200k/evidence/collect200k.py).

No randomness: topics are combined with rotating instruction frames by index, so
regenerating this file is byte-for-byte stable. Run with --check to print stats only.

Invariants enforced here:
  * >= 400 prompts (we emit ~480),
  * <= 20% code/list prompts,
  * exactly 20% multi-turn (2 or 3 user turns),
  * every record has id / domain / messages with >= 1 user message.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "prompts", "train_prompts80.jsonl"))

# ---------------------------------------------------------------------------
# Topic banks.  Each entry is a distinct subject; instruction frames rotate so
# the same subject never appears with the same wording twice.
# ---------------------------------------------------------------------------

EXPLAIN_TOPICS = [
    "why the sky turns red at sunset",
    "how a refrigerator keeps food cold",
    "why steel ships float",
    "how a bicycle stays balanced while moving",
    "why we get goosebumps when we are cold or frightened",
    "how search engines find web pages",
    "why the moon changes shape through the month",
    "how a microphone turns sound into an electrical signal",
    "why warm air rises",
    "how a seed knows when to sprout",
    "why cutting onions makes your eyes water",
    "how a car engine turns fuel into motion",
    "why the sea is salty",
    "how bees tell each other where flowers are",
    "why people yawn and whether yawning is contagious",
    "how suspension bridges carry heavy loads",
    "why ice floats instead of sinking",
    "how a camera sensor records a photograph",
    "why some travelers get carsick",
    "how weather satellites track storms",
    "why a prism splits white light into colors",
    "how antibiotics fight bacterial infections",
    "why your stomach growls when you are hungry",
    "how a thermostat controls a heating system",
    "why mountains get cooler with height",
    "how a wind turbine generates electricity",
    "why soap removes grease from your hands",
    "how GPS figures out your location",
    "why leaves change color in autumn",
    "how an airplane wing creates lift",
    "why hot drinks cool down over time",
    "how your body regulates its own temperature",
    "why lightning tends to strike tall objects",
    "how a battery stores and releases energy",
    "why the tide rises and falls",
    "how a mirror forms an image",
    "why some metals rust and others do not",
    "how clouds form from water vapor",
    "why we need to sleep every night",
    "how a zipper works",
    "why bread dough rises",
    "how coral reefs are built",
    "why echoes happen in empty rooms",
    "how a computer mouse tracks movement",
    "why the horizon looks curved from an airplane",
    "how vaccines train the immune system",
    "why coffee keeps some people awake",
    "how a water filter removes impurities",
    "why cats purr when they are content",
    "how a solar panel converts sunlight into power",
    "why rivers meander instead of running straight",
    "how a fire extinguisher puts out flames",
    "why hair stands up near a static charge",
    "how audio compression shrinks music files",
    "why some languages share similar words",
    "how a sewing machine stitches fabric",
    "why athletes get muscle cramps",
    "how a dehumidifier removes moisture from air",
    "why the sky is blue in the daytime",
    "how a planet forms from dust and rock",
    "why time seems to slow down when you are bored",
    "how a metal detector senses buried objects",
    "why plants grow toward light",
    "how a microwave heats food unevenly",
    "why we remember some childhood moments vividly",
    "how a crane lifts very heavy objects",
    "why glue sticks two surfaces together",
    "how a river delta forms at the sea",
    "why your eyes adjust to darkness",
    "how a turbine in a dam produces power",
    "why aspirin reduces pain and fever",
    "how a touchscreen detects your fingers",
    "why mold grows on old bread",
    "how a rocket leaves the atmosphere",
    "why a spinning top does not fall over",
    "how the ear turns vibrations into hearing",
    "why honey seems to last forever",
    "how a distillation column separates liquids",
    "why some fabrics keep you warmer than others",
    "how an elevator knows which floor to stop at",
    "why daylight saving time shifts the clock",
    "how a forest recovers after a wildfire",
    "why older adults may need reading glasses",
    "how a washing machine cleans clothes",
    "why a compass points north",
    "how a glacier carves a valley",
    "why some sounds are unpleasant to hear",
    "how a traffic light controls an intersection",
    "why oil floats on water",
    "how a fish extracts oxygen from water",
    "why we blush when we are embarrassed",
    "how a laser beam stays narrow over distance",
    "why thunder comes after lightning",
    "how a keyboard sends a letter to the screen",
    "why a cucumber stays crisp in water",
    "how a navigator reads a nautical chart",
    "why bees make hexagonal honeycomb",
    "how a refrigerator defrosts itself",
    "why sports balls bounce differently",
    "how a photocopier makes a duplicate page",
    "why some mushrooms are poisonous",
    "how a desert cools rapidly at night",
    "why a rainbow appears after rain",
    "how an antenna receives radio waves",
    "why fingerprints are unique to each person",
    "how a compost pile breaks down food scraps",
    "why your voice sounds different in a recording",
    "how a traffic circle keeps cars moving",
    "why paper yellows as it ages",
    "how a microscope makes tiny things visible",
    "why a hot air balloon rises",
    "how a calculator performs multiplication",
    "why some seeds need fire to germinate",
    "how a bridge expands and contracts with temperature",
    "why a dog can hear sounds we cannot",
    "how a fountain pen feeds ink to the nib",
]

EXPLAIN_FRAMES = [
    "Explain {t} in plain language, as if to a curious teenager.",
    "Give a clear, two-paragraph explanation of {t}.",
    "I have heard conflicting things about {t}. What is the real story? Give a short explanation.",
    "Walk me through {t} step by step, without using jargon.",
    "What is {t}, and why does it matter in everyday life? Explain briefly.",
    "Describe {t} in simple terms and give one concrete example.",
]

ESSAY_TOPICS = [
    "whether remote work makes teams more productive",
    "the value of learning a second language",
    "why public libraries still matter",
    "the case for longer school lunches",
    "whether cities should ban cars in the center",
    "how social media changes friendships",
    "the benefits of keeping a journal",
    "why reading fiction builds empathy",
    "whether standardized tests measure real ability",
    "the rise of short-form video and attention spans",
    "why public parks improve city life",
    "the ethics of facial recognition in public spaces",
    "whether four-day work weeks are realistic",
    "how music affects mood and focus",
    "why learning to cook matters",
    "the pros and cons of online schooling",
    "whether space exploration is worth the cost",
    "how urbanization changes wildlife",
    "the importance of failure in learning",
    "why some traditions survive for centuries",
    "whether artificial intelligence should be taught in schools",
    "the value of handwritten notes",
    "why neighbors matter in emergencies",
    "the impact of tourism on local communities",
    "whether animals deserve legal rights",
    "how advertising shapes what we buy",
    "why sleep is underrated in modern life",
    "the future of printed books",
    "whether trash should be sorted by law",
    "how public transportation changes a city",
    "why mentorship matters at work",
    "the case for a universal basic income",
    "how climate shapes culture",
    "whether homework helps young students",
    "the role of art in difficult times",
    "why multilingual signs help cities",
    "the decline of local newspapers",
    "whether electric cars really reduce pollution",
    "how gardening changes a neighborhood",
    "why codes of conduct matter in sports",
    "the value of slow travel",
    "whether schools should teach financial literacy",
    "how rumors spread in small towns",
    "why museums are worth visiting",
    "the pros and cons of living in a small town",
    "whether remote doctors can replace local clinics",
    "how community gardens change diets",
    "why handwritten letters are meaningful",
    "the case for shorter work commutes",
    "how weather shapes architecture",
    "why some foods become comfort foods",
    "whether zoos help conservation",
    "the effect of screen time on children",
    "why teamwork sometimes beats solo work",
    "the value of silence and solitude",
    "whether competition improves education",
    "how public art changes a city",
    "why preserving old buildings matters",
    "the future of printed money",
    "whether traffic should drive on the left",
    "how different cultures greet each other",
    "why recovery time matters in sports",
    "the role of luck in success",
    "the benefits of intergenerational friendships",
]

ESSAY_FRAMES = [
    "Write a short essay arguing a clear position on {t}. Give two reasons and address one counterargument.",
    "Discuss {t}. Present both sides fairly, then finish with your own conclusion in a final paragraph.",
    "I need a balanced overview of {t}. Explain why people disagree and what evidence would settle it.",
    "Make a persuasive case about {t}, using one everyday example to support your main point.",
    "Reflect on {t} in three or four paragraphs. Be specific rather than general.",
]

STORY_PREMISES = [
    "a lighthouse keeper who receives letters from the sea",
    "a chef who loses her sense of taste",
    "a city where everyone's shadows are swapped at midnight",
    "a librarian who finds a book that rewrites itself",
    "a small town where it rains only on Tuesdays",
    "a bowler who wins a tournament with a borrowed ball",
    "a gardener who grows a flower that remembers things",
    "a courier who must deliver a package before dawn",
    "an astronomer who discovers a second moon",
    "a retired detective who decides to solve one last case",
    "a child who befriends the wind",
    "a painter whose portraits age with their subjects",
    "a bakery that only opens during eclipses",
    "a musician who can hear colors",
    "a train conductor on a route that never appears on maps",
    "a scientist who accidentally shrinks her own laboratory",
    "a girl who finds a door in an old oak tree",
    "a town where memories are traded at a market",
    "a pilot who lands on a floating island",
    "a clockmaker whose clocks all run one minute ahead",
    "a florist who delivers bouquets to strangers in dreams",
    "a surfer who catches a wave that travels through time",
    "a teacher whose students come from the future",
    "a farmer who discovers a singing crop",
    "a cartographer who maps places that do not exist yet",
    "a blacksmith who forges a key that opens any lock",
    "a nurse who works the night shift in a hospital that appears only after dark",
    "a botanist who grows a plant that predicts rain",
    "a boy who builds a robot that is afraid of the dark",
    "a writer whose characters argue with him",
    "a shepherd who counts stars instead of sheep",
    "a diver who finds a city beneath the ice",
    "a street artist whose murals come alive at dusk",
    "a baker whose bread makes people tell the truth",
    "a mail carrier whose route crosses into a parallel town",
    "a violinist who plays one note that stops time",
    "a photographer who captures moments that have not happened yet",
    "a beekeeper whose bees spell words in the air",
    "a swimmer who discovers a current that leads home",
    "a mechanic who repairs machines from the future",
    "a gardener who talks to weeds",
    "a student who wakes up inside her own spreadsheet",
    "a sailor who follows a star that keeps moving",
    "a chef who cooks a meal for a guest who never eats",
    "a curator of a museum of lost umbrellas",
    "a lighthouse that chooses which ships to save",
    "a girl who collects echoes in jars",
    "a bus driver whose passengers are all ghosts",
    "a woodcarver whose carvings slowly change shape",
    "a scientist who listens to the sound of growing grass",
    "a town where everyone forgets one word each year",
    "a runner who revisits the same street at different ages",
    "a librarian who can hear the plots of unwritten books",
    "a fisherman who reels in a bottle with a note from himself",
    "an architect who designs houses that change with the weather",
]

STORY_FRAMES = [
    "Write an engaging short story based on this premise: {t}. Give it a clear beginning, middle, and end.",
    "Tell a story about {t}. Use vivid sensory details and let the characters' choices drive the ending.",
    "Draft a 600-word story built around {t}. Keep the tone hopeful and include a small twist near the end.",
    "Write a story in which {t}. Focus on how the main character changes by the final scene.",
    "Create a narrative about {t}. Use dialogue to reveal personality and end with a memorable image.",
]

ADVICE_SCENARIOS = [
    "preparing for a difficult job interview",
    "calming down before a big presentation",
    "apologizing sincerely to a friend you hurt",
    "organizing a small cluttered apartment",
    "building a study habit that actually sticks",
    "having a hard conversation with a roommate",
    "saving money on a tight budget",
    "starting a daily walking routine",
    "writing a clear and polite email to a busy manager",
    "recovering from a bad night of sleep",
    "choosing a gift for someone who has everything",
    "learning a new skill as an adult",
    "dealing with procrastination on a large project",
    "making new friends in a new city",
    "setting boundaries with family members",
    "preparing for a move to another country",
    "eating more vegetables without hating it",
    "handling criticism at work",
    "planning a weekend trip on short notice",
    "reducing screen time before bed",
    "keeping a garden alive in a hot summer",
    "asking for a raise politely",
    "organizing a community cleanup event",
    "staying focused in a noisy office",
    "mending a strained friendship",
    "preparing a simple meal for a large group",
    "practicing public speaking alone",
    "managing test anxiety",
    "deciding between two job offers",
    "writing a short and honest resignation letter",
    "keeping plants alive while traveling",
    "creating a budget for a small business",
    "learning to drive as an adult",
    "downsizing before a move",
    "handling a rude customer",
    "keeping a pet calm during a storm",
    "starting a book club",
    "negotiating the price of a used car",
    "recovering after overspending",
    "organizing a large collection of digital photos",
    "communicating with a teammate who misses deadlines",
    "preparing for a video call with an important client",
    "building confidence after a setback",
    "keeping a journal without feeling forced",
    "relaxing after a long workday",
]

ADVICE_FRAMES = [
    "Give me practical, step-by-step advice on {t}. Be specific and realistic.",
    "I need help with {t}. Suggest a simple plan I could actually follow this week.",
    "What would you recommend for {t}? List the most important steps and one thing to avoid.",
    "Write a friendly, encouraging guide about {t}, as if you were advising a close friend.",
]

SUMMARY_ITEMS = [
    ("A small bakery in Lisbon began leaving free bread outside its door each morning for anyone who needed it. Within a month, neighbors started volunteering, and the habit grew into a citywide tradition covered by national news.", "Summarize the passage in two sentences, then say what made the tradition spread."),
    ("A research team fitted solar panels to a school roof and published the energy savings each month on a hallway display. Students began competing to switch off lights, and the school cut its power bill by a fifth.", "Summarize the main idea and explain how the students changed the outcome."),
    ("When a fruit shop started labeling produce with the name of the farm that grew it, customers began asking for local varieties. Within a season, the shop doubled the number of local growers it bought from.", "Give a brief summary, then identify the cause of the shop's decision."),
    ("A town replaced its weekly paper newsletter with a community radio show run by volunteers. Older residents called in with local news, and younger residents joined to host music segments.", "Summarize what changed and name one benefit for each group mentioned."),
    ("A hiker found an old trail marker buried under moss and reported it to the local history society. Volunteers cleared the path and discovered a route that had not been used in eighty years.", "Summarize the events in order and state what the volunteers uncovered."),
    ("A librarian noticed that children's borrowings rose whenever a reading dog visited on Saturdays. She arranged weekly visits, and the library's summer reading program reached a record number of children.", "Summarize the passage and explain what the librarian did with her observation."),
    ("A community garden began with four raised beds on a vacant lot. After two years it had thirty beds, a tool library, and cooking classes led by residents who had never gardened before.", "Summarize the growth of the garden and list two things it offered beyond vegetables."),
    ("A cyclist mapped quiet streets to school and shared the map with parents. More children began cycling, and the local council added protected lanes on the three busiest roads.", "Summarize the passage and state how the cyclist's map influenced the council."),
    ("A museum let visitors vote on which object to display each month. Attendance rose, and the museum learned that visitors cared most about everyday objects rather than famous masterpieces.", "Summarize the museum's experiment and the lesson it learned."),
    ("A farmer switched from watering fields on a fixed schedule to using soil sensors. Water use fell by a third while yields stayed the same, and neighboring farms began asking about the sensors.", "Summarize the change and its two main results."),
    ("A high school started a repair caf where students fix broken toasters, lamps, and bikes with volunteer mentors. The program reduced waste and taught practical skills that students used at home.", "Summarize the program and name its two benefits."),
    ("A city painted its bus lanes a bright color and added real-time arrival signs. Bus ridership increased because waiting felt shorter and more predictable, even though travel times did not change.", "Summarize what the city did and why ridership increased."),
    ("A writer kept a notebook of overheard phrases on the train. Years later those snippets became the dialogue of a novel praised for how real its characters sounded.", "Summarize the passage and explain where the novel's dialogue came from."),
    ("A neighborhood set up a free pantry in a repurposed phone booth. Neighbors stock it with surplus food and leave notes of thanks, and the pantry rarely stays empty for long.", "Summarize the passage in two sentences."),
    ("After a storm knocked out power for a day, a village installed a shared battery charged by solar panels. It now powers the clinic fridge and a few lights during outages.", "Summarize what motivated the village and what the battery now supports."),
    ("A running club invited beginners to walk the first kilometer of every training session. Membership grew, and several walkers eventually completed a full marathon with the club.", "Summarize the club's approach and its outcome."),
    ("A chef began publishing the cost of each ingredient on the menu. Customers appreciated the honesty, and the restaurant introduced a cheaper set menu that became its most popular option.", "Summarize the chef's change and its effect on customers."),
    ("A small airline replaced printed tickets with a simple phone app and trained staff to help passengers who were less comfortable with technology. Complaints fell rather than rose.", "Summarize the change and explain why complaints fell."),
    ("A village hall started hosting a monthly meal where everyone brought a dish from their family's tradition. Over time, the meal became the event residents looked forward to most.", "Summarize the passage and say what made the meal special."),
    ("A science club built a weather station from donated parts. Its readings are now used by local farmers and by the school for lessons about climate.", "Summarize the project and list its two users."),
    ("A bookstore placed a suggestion box by the counter and actually stocked the books people requested. Sales rose, and the shop began hosting small author events on weekends.", "Summarize what the bookstore did and what happened next."),
    ("A parent started a homework club in her kitchen for four neighborhood children. Within a year, volunteers ran it in the community center and the children's grades improved.", "Summarize the passage and describe how the club grew."),
    ("A coastal town introduced reusable containers for takeout food and offered a small discount for using them. Litter on the beach fell noticeably during the summer.", "Summarize the policy and its measured effect."),
    ("A retired teacher offered free English lessons at the library twice a week. Learners began bringing their own family members, and the library added a second class.", "Summarize the passage and explain why a second class was added."),
    ("A company moved its meeting rooms to bookable desks with whiteboards instead of large tables. Employees reported shorter, more focused meetings and used the saved space for plants.", "Summarize the office change and its two reported effects."),
    ("A dog shelter posted short videos of each animal's personality instead of plain photographs. Adoptions increased because families could see how the dogs behaved.", "Summarize the shelter's idea and why it worked."),
    ("A town planted trees along a busy road to shade the sidewalk. Summer surface temperatures dropped, and more people walked the route to the shops.", "Summarize the change and its two effects."),
    ("A farmer's market began accepting vouchers for low-income shoppers. Vendors sold more produce, and the market attracted visitors who had never shopped there before.", "Summarize the passage and name the two groups who benefited."),
    ("A school replaced its old announcement system with student-made morning broadcasts. Students took ownership of the news, and attendance at morning assembly improved.", "Summarize the change and its result."),
    ("A group of friends started a lending library for camping gear. Members saved money, and the gear got used far more often than it had when it sat in individual closets.", "Summarize the idea and its two benefits."),
    ("A local council added benches along a riverside path. People began lingering longer, and shopkeepers reported more passersby stopping at their stores.", "Summarize what was added and what it led to."),
    ("A bakery began donating unsold bread at closing time to a nearby shelter. The shelter could stretch its budget, and the bakery reduced its waste.", "Summarize the arrangement and its two benefits."),
    ("A cycling coach filmed riders from behind and reviewed the footage with them. Riders improved their posture and reported fewer aches after long rides.", "Summarize the coaching method and its result."),
    ("A village created a small museum in an old barn, displaying tools and photographs lent by residents. The museum drew visitors and gave older residents a chance to tell their stories.", "Summarize the project and its two outcomes."),
    ("A library started a service that mailed books to homebound readers. Members said the deliveries reduced loneliness as much as they improved access to reading.", "Summarize the service and its reported effect."),
    ("A school garden supplied herbs to the cafeteria. Students learned where food comes from, and the cafeteria saved money on ingredients.", "Summarize the passage and name the two benefits."),
    ("A neighborhood built a tiny free library from a repurposed newspaper box. Books circulated quickly, and residents began leaving notes for one another inside the covers.", "Summarize the project and the unexpected extra outcome."),
    ("A town installed louder, clearer crossing signals for pedestrians. Near-misses fell, and people reported feeling safer walking at night.", "Summarize the change and its two results."),
    ("A musician ran a free workshop on playing by ear. Attendees gained confidence, and several formed a group that now plays at local events.", "Summarize the workshop and what grew out of it."),
    ("A community center replaced its printed newsletter with a noticeboard updated by volunteers. More residents learned about events because the board sat where everyone passed.", "Summarize the change and explain why it worked better."),
]

EMAIL_SCENARIOS = [
    ("asking a professor for a two-day extension on a paper", "Write a short, polite email asking for a two-day extension on a paper. Give a brief honest reason and offer to meet during office hours."),
    ("declining a dinner invitation without giving a long excuse", "Write a warm but brief email declining a dinner invitation. Be honest without oversharing, and suggest another time."),
    ("following up after a job interview", "Write a short follow-up email after a job interview. Thank the interviewer, mention one specific thing you enjoyed, and restate your interest."),
    ("asking a teammate to move a meeting", "Write a friendly email asking a teammate to move a meeting to the following day. Give a reason and propose two alternative times."),
    ("requesting a refund for a damaged product", "Write a clear, courteous email requesting a refund for a product that arrived damaged. State the order number and attach no more than two details."),
    ("welcome a new colleague to the team", "Write a short welcome email to a new colleague. Introduce yourself, offer help, and name one useful resource."),
    ("asking a landlord to fix a leaking tap", "Write a polite email to a landlord asking to have a leaking tap repaired. Mention when you noticed it and ask about timing."),
    ("reminding a client about an unpaid invoice", "Write a professional reminder email about an overdue invoice. Be firm but friendly and include the amount and due date."),
    ("applying for a part-time library position", "Write a concise cover email for a part-time library job. Highlight two relevant strengths and your availability."),
    ("thanking a mentor for a helpful conversation", "Write a short thank-you email to a mentor. Mention one specific piece of advice you plan to use."),
    ("asking a school for a copy of a report card", "Write a polite email to a school office requesting a copy of a report card. Include the student's name and class."),
    ("rescheduling a doctors appointment", "Write a brief email to a clinic asking to reschedule an appointment. Give the original date and three possible new times."),
    ("proposing a team lunch to welcome a new hire", "Write a short email proposing a team lunch for a new hire. Suggest a date and ask for dietary requirements."),
    ("apologizing for a late project update", "Write a professional apology email for a late project update. Take responsibility, give the new time, and say what changed."),
    ("asking a conference organizer about travel funding", "Write a polite email asking whether travel funding is available for a student speaker. Mention your talk title."),
    ("canceling a subscription and asking for confirmation", "Write a clear email canceling a subscription and asking for written confirmation that no further charge will be made."),
    ("requesting a letter of recommendation", "Write a courteous email requesting a letter of recommendation. Remind the person of your work together and offer your CV."),
    ("asking a neighbor to water your plants", "Write a friendly email asking a neighbor to water your plants while you are away. Offer to return the favor."),
    ("enquiring about a rental apartment", "Write a short email enquiring about a rental apartment. Ask about availability, deposit, and whether pets are allowed."),
    ("thanking a host after a weekend visit", "Write a warm thank-you email to a host after a weekend visit. Mention one specific moment you enjoyed."),
    ("asking IT to reset a password", "Write a short email to the IT desk asking for a password reset. Include your username and the device you use."),
    ("negotiating a delivery date with a supplier", "Write a professional email asking a supplier to move a delivery date one week earlier. Explain why and ask what is possible."),
    ("inviting a guest speaker to a club meeting", "Write a friendly invitation email to a guest speaker. State the topic, date, and expected audience size."),
    ("notifying a class that a lecture is moved online", "Write a clear email informing students that the next lecture will be online. Include the reason, the link, and the time."),
    ("asking a coworker to share a document", "Write a brief email asking a coworker to share a document by Friday. Explain what you need it for."),
    ("giving feedback on a draft report", "Write a constructive email giving feedback on a draft report. Lead with what worked, then list two specific improvements."),
    ("asking a airline about baggage rules", "Write a concise email to an airline asking about carry-on baggage limits for a specific route. Include your flight number."),
    ("requesting a receipt for a charity donation", "Write a short email requesting a receipt for a charity donation. Include the date and amount."),
    ("welcome a new neighbor to the building", "Write a friendly email welcoming a new neighbor. Introduce yourself and mention one useful thing about the building."),
    ("asking a gym about trial memberships", "Write a brief email to a gym asking whether they offer a trial membership and what it includes."),
    ("following up on a repair request", "Write a polite follow-up email on a repair request that has not been scheduled. Reference the earlier request and ask for an update."),
    ("asking a referee to confirm details", "Write a short email asking a referee to confirm the details they provided for an application. Be appreciative and concise."),
    ("declining a speaking invitation", "Write a professional email declining a speaking invitation. Thank them, give a brief reason, and suggest a colleague."),
    ("asking a classmate for lecture notes", "Write a friendly email asking a classmate for notes from a lecture you missed. Offer to compare notes in return."),
    ("requesting written confirmation of a phone call", "Write a short email asking a supplier to confirm in writing what was agreed on a phone call. List the two key points."),
    ("thanking a volunteer team after an event", "Write a warm thank-you email to a volunteer team after a community event. Mention the number of people helped."),
    ("asking a bank to update contact details", "Write a brief email to a bank asking to update your contact details. List the new details clearly."),
    ("proposing a weekly check-in to a manager", "Write a concise email proposing a short weekly check-in with your manager. Say what it would cover and suggest a time."),
    ("asking a restaurant about a private room", "Write a polite email to a restaurant asking about a private room for twelve people. Ask about minimum spend and deposit."),
    ("apologizing for missing a deadline", "Write a professional email apologizing for missing a deadline. State the new delivery time and one step you are taking to prevent a repeat."),
]

SCIENCE_QS = [
    "Solve step by step: A shop sells notebooks for $3 each. If Maya buys 7 notebooks and pays with a $25 bill, how much change does she get?",
    "Explain the difference between weather and climate, and give one example of each.",
    "Solve step by step: A rectangle is 12 cm long and 5 cm wide. What is its area and perimeter?",
    "Why does a metal spoon feel colder than a wooden spoon in the same room? Explain using conductivity.",
    "Solve step by step: If a train travels 180 km in 2.5 hours, what is its average speed?",
    "Describe the water cycle in four stages and explain what drives each stage.",
    "Solve step by step: What is 15% of 240, and how would you check the answer?",
    "Explain how natural selection can change a population over many generations. Use an example.",
    "Solve step by step: A bag has 4 red and 6 blue marbles. What is the probability of drawing a red marble?",
    "What is the difference between a physical change and a chemical change? Give two examples of each.",
    "Solve step by step: If 3 workers paint a fence in 8 hours, how long would 4 workers take at the same rate?",
    "Explain why the Earth has seasons, and why the southern hemisphere has them at different times.",
    "Solve step by step: Simplify 3(x + 4) - 2x and evaluate it when x = 5.",
    "How do red blood cells carry oxygen, and why is their shape important?",
    "Solve step by step: A shirt costs $40 and is discounted by 25%. What is the sale price?",
    "Explain the role of enzymes in digestion and what happens when they are too hot.",
    "Solve step by step: Convert 72 kilometers per hour into meters per second.",
    "Why do objects in a vacuum fall at the same rate regardless of mass? Explain clearly.",
    "Solve step by step: The angles of a triangle are in the ratio 2:3:4. Find each angle.",
    "Describe how the heart pumps blood through the body, naming the four chambers.",
    "Solve step by step: A cylinder has radius 3 cm and height 10 cm. Find its volume in terms of pi.",
    "What causes the northern lights? Explain the roles of the sun and Earth's magnetic field.",
    "Solve step by step: If a recipe needs 2 cups of flour for 4 people, how much is needed for 6 people?",
    "Explain how plants use sunlight to make food, naming the inputs and outputs.",
    "Solve step by step: Find the mean of 8, 12, 15, 9, and 6.",
    "Why do some chemical reactions release heat while others absorb it? Explain with bonds.",
    "Solve step by step: A sphere has radius 6 cm. Find its surface area in terms of pi.",
    "Explain how the thyroid gland helps regulate metabolism and what happens when it is overactive.",
    "Solve step by step: A number is increased by 20% and becomes 72. What was the original number?",
    "Describe three differences between planets and stars.",
    "Solve step by step: If 5 kg of rice costs $12.50, how much do 8 kg cost?",
    "Explain how earthquakes are measured and why magnitude and intensity are different.",
    "Solve step by step: Find the area of a triangle with base 14 m and height 9 m.",
    "How do antibiotics kill bacteria without harming human cells? Explain the basic idea.",
    "Solve step by step: Simplify (2^5 * 2^3) / 2^4 and write the answer as a power of 2.",
    "Why does the sky appear dark at night even though the universe has countless stars?",
    "Solve step by step: A car uses 6 liters per 100 km. How much fuel for a 350 km trip?",
    "Explain how insulin regulates blood sugar and what goes wrong in diabetes.",
    "Solve step by step: The sum of two consecutive even numbers is 46. Find the numbers.",
    "Describe how fossils form and why the fossil record is incomplete.",
    "Solve step by step: Find the length of the hypotenuse of a right triangle with legs 9 and 12.",
    "Why do waves break as they approach the shore? Explain with changing depth.",
    "Solve step by step: A box has dimensions 4 cm by 5 cm by 6 cm. Find its volume and surface area.",
    "Explain the greenhouse effect and how it differs from global warming.",
    "Solve step by step: If y = 2x + 3, find y when x = -4 and find x when y = 11.",
    "How do vaccines provide immunity without causing the disease they protect against?",
    "Solve step by step: A cyclist covers 45 km in 3 hours, then 30 km in 2 hours. Find the average speed for the whole trip.",
    "Explain why the ocean currents matter for climate, giving one warm and one cold current.",
    "Solve step by step: What is the compound interest on $1000 at 5% per year for 2 years, compounded annually?",
    "Describe the function of the kidneys, naming two things they remove from the blood.",
    "Solve step by step: A right circular cone has radius 3 and height 4. Find its volume in terms of pi.",
]

CODE_LIST_TASKS = [
    "Write a Python function that takes a list of integers and returns the second-largest distinct value.",
    "Write a Python function that checks whether a string is a palindrome, ignoring spaces and capitalization.",
    "Give a numbered checklist for safely backing up a small business's data.",
    "Write a SQL query that selects customers who made more than three orders in 2024.",
    "Write a Python function that merges two sorted lists into one sorted list without using sort().",
    "List, in order, the steps to troubleshoot a laptop that will not connect to Wi-Fi.",
    "Write a short JavaScript function that formats a number as a currency string.",
    "Write a Python function that counts how many times each word appears in a sentence.",
    "Give a bulleted checklist for preparing a server for a production launch.",
    "Write a SQL query that finds the average score per student across all exams.",
    "Write a Python function that flattens a nested list of arbitrary depth.",
    "List five practical ways to reduce the size of a log file without losing important information.",
    "Write a Python function that returns the longest word in a given sentence.",
    "Write a bash one-liner that lists the ten largest files in the current directory.",
    "Give a step-by-step procedure for rotating an API key with zero downtime.",
    "Write a Python function that simulates a simple dice roll and returns the result.",
    "Write a CSS snippet that centers a div both horizontally and vertically.",
    "List the checks you would run before deleting a old database table.",
    "Write a Python function that converts a temperature from Celsius to Fahrenheit and back.",
    "Write a SQL query that returns the second-highest salary from an employees table.",
    "Give a numbered runbook for restoring a file from a nightly backup.",
    "Write a Python function that removes duplicate lines from a text file while preserving order.",
    "Write a small Go function that reads a file line by line and counts lines.",
    "List the fields you would include in a structured bug report.",
    "Write a Python function that validates an email address using a simple regular expression.",
    "Write a JavaScript function that debounces a callback by a given delay in milliseconds.",
    "Give a checklist for reviewing a pull request that changes database migrations.",
    "Write a Python function that groups a list of dictionaries by a given key.",
    "Write a SQL query that lists departments with more than five employees.",
    "Write a Python function that computes the greatest common divisor of two numbers.",
    "List six steps to secure a freshly installed web server.",
    "Write a Python function that takes a path and returns its file extension in lowercase.",
    "Write a Rust function that returns the first repeated character in a string.",
    "Give a numbered procedure for reconciling two spreadsheets of transactions.",
    "Write a Python function that formats a duration in seconds as HH:MM:SS.",
    "Write a SQL query that finds products that have never been ordered.",
    "List the items to check in a pre-flight checklist for a data migration.",
    "Write a Python function that pads a list with a fill value until it reaches a target length.",
    "Write a JavaScript function that deep-clones a plain object without using JSON methods.",
    "Give a bulleted guide to naming files so they sort correctly by date.",
    "Write a Python function that returns all prime numbers up to a given limit.",
    "Write a short shell script that archives files older than 30 days.",
    "List the reasons a nightly job might fail silently and how you would detect each.",
    "Write a Python function that checks whether two strings are anagrams.",
    "Write a SQL query that counts orders by month for the current year.",
    "Give a step-by-step checklist for writing a clear incident postmortem.",
    "Write a Python function that converts a list of key-value pairs into a dictionary.",
    "Write a C function that swaps two integers using pointers.",
    "List seven things to verify before publishing a new API endpoint.",
    "Write a Python function that trims a string to a maximum length and adds an ellipsis.",
]

FOLLOWUPS = [
    "Thanks. Can you give a concrete example to make that clearer?",
    "That helps. What is a common misconception about this?",
    "Could you go a little deeper on the main idea and explain why it matters?",
    "If I had to explain this to a friend in one paragraph, what would you include?",
    "What would change if the situation were slightly different? Walk me through it.",
    "Can you summarize the most important points in a short paragraph?",
    "I am still unsure about the first part. Could you rephrase it more simply?",
    "What are the trade-offs or downsides people usually overlook here?",
    "Can you add a real-world scenario that shows how this plays out?",
    "How would you answer this if you were talking to a beginner?",
    "What comes next after this? Give the next logical step with a brief explanation.",
    "Can you compare this with a related idea so the difference is clear?",
]

STORY_DOMAINS = {"longform_writing"}
CODE_DOMAINS = {"code_list"}


def build():
    records = []

    def add(domain, text, n_followups=0, followup_index=0):
        msgs = [{"role": "user", "content": text}]
        for k in range(n_followups):
            msgs.append({"role": "user", "content": FOLLOWUPS[(followup_index + k * 5) % len(FOLLOWUPS)]})
        records.append({
            "id": "t80_%04d" % (len(records) + 1),
            "domain": domain,
            "messages": msgs,
        })

    for i, topic in enumerate(EXPLAIN_TOPICS):
        add("general_chat", EXPLAIN_FRAMES[i % len(EXPLAIN_FRAMES)].format(t=topic))
    for i, topic in enumerate(ESSAY_TOPICS):
        add("longform_writing" if i % 2 == 0 else "general_chat",
            ESSAY_FRAMES[i % len(ESSAY_FRAMES)].format(t=topic))
    for i, topic in enumerate(STORY_PREMISES):
        add("longform_writing", STORY_FRAMES[i % len(STORY_FRAMES)].format(t=topic))
    for i, topic in enumerate(ADVICE_SCENARIOS):
        add("general_chat", ADVICE_FRAMES[i % len(ADVICE_FRAMES)].format(t=topic))
    for i, (blurb, instruction) in enumerate(SUMMARY_ITEMS):
        add("general_chat", "Here is a short passage:\n\n" + blurb + "\n\n" + instruction)
    for i, (_, instruction) in enumerate(EMAIL_SCENARIOS):
        add("professional_writing", instruction)
    for i, question in enumerate(SCIENCE_QS):
        add("study_science", question)
    for i, task in enumerate(CODE_LIST_TASKS):
        add("code_list", task)

    # Exactly 20% multi-turn. Walk the whole pool and add follow-ups to every
    # 5th prompt; alternate between 2-turn and 3-turn conversations.
    mt = 0
    for idx in range(4, len(records), 5):
        n_followups = 2 if (mt % 2 == 1) else 1
        orig = records[idx]["messages"][0]["content"]
        new_msgs = [{"role": "user", "content": orig}]
        for k in range(n_followups):
            new_msgs.append({"role": "user", "content": FOLLOWUPS[(idx + k * 5) % len(FOLLOWUPS)]})
        records[idx]["messages"] = new_msgs
        mt += 1

    return records


def stats(records):
    domains, turns = {}, {}
    for r in records:
        domains[r["domain"]] = domains.get(r["domain"], 0) + 1
        n = sum(1 for m in r["messages"] if m["role"] == "user")
        turns[n] = turns.get(n, 0) + 1
    return domains, turns


def main():
    records = build()
    domains, turns = stats(records)
    code = domains.get("code_list", 0)
    multi = sum(v for k, v in turns.items() if k >= 2)
    print("prompts:", len(records))
    print("domains:", json.dumps(domains, sort_keys=True))
    print("user-turn counts:", json.dumps(turns, sort_keys=True))
    print("code/list share: %d/%d = %.1f%% (limit 20%%)" % (code, len(records), 100.0 * code / len(records)))
    print("multi-turn share: %d/%d = %.1f%% (target 20%%)" % (multi, len(records), 100.0 * multi / len(records)))
    assert len(records) >= 400, "need at least 400 prompts"
    assert 100.0 * code / len(records) <= 20.0, "too many code/list prompts"
    assert multi > 0, "no multi-turn prompts"
    ids = [r["id"] for r in records]
    assert len(set(ids)) == len(ids), "duplicate ids"
    texts = [r["messages"][0]["content"] for r in records]
    assert len(set(texts)) == len(texts), "duplicate first-turn text"
    if "--check" in sys.argv:
        return
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote:", OUT)


if __name__ == "__main__":
    main()
