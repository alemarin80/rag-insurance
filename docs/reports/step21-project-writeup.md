# Finding the right policy passage: an insurance chatbot case study

I wanted to see whether a chatbot could answer a question about Norwegian insurance terms and show which passage supported its answer. I built a prototype around five policy documents and tested three things separately: whether search found the relevant passage, whether the answer used it correctly, and how long a person had to wait on a phone. Changing the search method made the clearest difference.

This is an independent project using five Fremtind policy documents. It is not affiliated with or endorsed by Fremtind, and the prototype is not intended for coverage or claims decisions.

## What changed the search results

The first version searched by meaning using vector embeddings. The version I deployed combines that with BM25 keyword search. The two methods complement each other: matching by meaning can help when a question uses different words, while keyword matching can help surface exact policy terms.

I measured retrieval on 78 questions with known answer passages: 53 for development and 25 held out for testing. The main score, nDCG@5, rewards finding the expected passage near the top of the search results. On the held-out questions, the combined search scored **0.976** on the original wording and **0.871** on reworded questions, compared with **0.836** and **0.752** for vector search alone. Against the earlier hybrid method that used PostgreSQL keyword search, the new hybrid scored **0.125 higher** on the original wording, a measurable gain in the paired comparison. These are retrieval scores, not answer-accuracy percentages.

Two approaches didn't earn a place in the deployed search. A separate reranker improved one development comparison but showed no measurable gain on the held-out set. Model-written notes added to chunks helped some questions and hurt others, with no measurable overall gain in the runs tested. A tool-using agent also cost time: it took **2.2 times** the median latency of the regular answer path in a 20-question comparison. Human grading found **18 correct answers versus 17**, but the questions weren't designed to test when multiple searches help. I kept the simpler path as the chat default.

## From the phone to a cited answer

Better search gave the model better passages to work with. On the phone, a different problem remained: the screen could sit quiet while the app worked. I deployed the API to Azure Container Apps and used Azure OpenAI (GPT-5.4 mini) to generate answers from the retrieved passages. The chat now shows progress during search, generation, and validation, but waits until the checks finish to show the answer and citations.

In one live test, the corrected example asked about theft from a private outdoor area that isn't shared. The chat received its first progress event after **0.53 seconds** and the checked answer after **7.11 seconds**, with two contents-policy citations. The first number measures how soon the app gives feedback, not how soon it gives an answer. One request doesn't establish typical latency or show that the full answer became faster.

## What the demo doesn't prove

Finding an answer-shaped passage isn't the same as citing the right policy. The demo made that concrete when I asked for a house-insurance deductible. The collection contained contents, vehicle, and travel policies, but no house-insurance policy, so refusing to give a number was the right response.

To look beyond one phone interaction, I also ran the 20-question evaluation script directly against the answer pipeline, using Azure OpenAI for generation. This bypassed the deployed web API and ran before the chat's streaming and stricter output checks. Compared with the earlier baseline, the right-policy citation check stayed at **14/15**, while the automated refusal check fell from **18/20 to 16/20**. Both model and environment changed, so that comparison doesn't isolate a cause or measure the final chat's answer quality.

The next evaluation should test three cases separately: questions one policy can answer, questions that require comparing two policies, and questions the collection can't answer. The question I'd ask an insurer is: **What evidence would convince you that an answer is supported by the right policy—and when should the system refuse or hand off to a person?**
