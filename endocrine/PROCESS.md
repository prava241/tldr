My mom is a WhatsApp mom — she is constantly forwarding me some story about microwaves causing cancer or plastic in the instant ramen. I always thought she was being too paranoid, but lately I have come to realize that there are many problems with our food systems. Several months ago I saw a documentary called _The Plastic Detox_, where several couples with infertility problems go to very drastic lengths to cut plastic out of their lives, and some of them were actually able to conceive at the end of it. Understanding our food systems has been at the back of my mind for a while, so I thought it would be a good starting point for this project.

In November, the WHO released the _State of the Science of Endocrine Disrupting Chemicals_, which seems like a very rich source of information about this topic. However, I haven’t really seen people talking about it, and it’s a very long document that doesn’t seem to have specific recommendations for how to avoid these chemicals. My goal was to use LLMs to parse this document, construct a mental model of relevant entities, and come up with specific actions I can take to reduce my exposure. I would also like to understand the status of regulation of these chemicals.

**endocrine_v1.py:** This was my first stab at the problem. I wrote all the code by hand, except for the API key env var portion. I used tokens from Sail Research because I work there. 

I decided to model the problem with the following types:
* Chemicals, which have Names, Formulas, Roles, and may be Well-understood
* Disruptions, which are caused by Chemicals, affect certain Body Systems of certain Demographics, and are supported by Evidence
* Exposures, which expose Chemicals through Pathways to Demographics, also supported by Evidence

I wrote a parser for the table of contents, inspired by my college compilers project. I used an LLM tool call to get the most relevant sections for extraction of relevant entities from the document. I then sent these sections to an LLM to extract chemicals, disruptions, and exposures.

The problem with v1: I used the Thinking Machines Inkling 2 Mini model. Why? I have friends who work at Thinking Machines, Sail serves it, and it’s a low-intelligence, low-cost model. When you ask an LLM what sections of the chemical report are relevant for extracting all the chemicals, it will tell you to read most of the document. Little Mini cannot handle all of that. The LLM calls were slow, extraction was poor, and the results were not useful.

**endocrine_v2.py:** I decided to approach this with context lengths and LLM costs in mind. I had done a few take-home projects for some agent engineering companies about a year ago, so I had some ideas about this.

1. Previously, my types combined entities with relational information. I changed my model to be more like a knowledge graph, where entities were only responsible for storing identity, and there was a separate fact type responsible for storing relationships.
2. Instead of identifying relevant sections of the document, I decided to have the model read the entire thing in overlapping chunks, then consolidated information using analytical techniques and LLM calls.
3. I used more parallelism. Async/await is your friend!

This time, I used AI to write the env var portion, some of the extraction prompts, and the chemical name and formula deterministic normalization. I also slightly increased the scope of entities I was modeling — this time, I collected Regulators, who use Regulations to regulate Chemicals and Sources.

So far, I’ve produced **REPORT.md**, which answers these questions:
* Which chemicals are the most harmful and least regulated?
* Which chemical disruptions are the most impactful and to whom?
* What is the worst exposure source of EDCs?
There was very little thought behind these questions, it was simply a validation of the data collection and synthesis mechanism. I did not ask questions about regulators, even though I collected data about this. While the goal of this project is to be able to answer questions that have little thought behind them, asking the right questions will be an important part of the development process.

After reading the report, I have come up with the following areas for improvement:
* entities are allowed to be nonspecific -- "adverse impacts" are an allowed Disruption, "everyday household environment" is an allowed Exposure, etc. Fixing this will likely require changing prompts.
* Evidences are allowed to be the survey itself -- when I came up with the entity, I envisioned Evidence being the source the survey cited, not the survey itself. 
* the data and report are not formatted enough -- there are formatting issues in the prompt responses, the chemical formula is not always present, entity names are nonstandardized. Fixing this will require more deterministic logic.
* the LLM cost is untracked -- my baseline for this project is a conversation with Claude Code, where I asked it to summarize the document and it read the entire PDF 7 times. I am aiming to come up with a reasonable report using 2 reads of the entire survey.
