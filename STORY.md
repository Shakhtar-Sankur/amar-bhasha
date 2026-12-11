# আমার ভাষা · Amar Bhasha: what computers charge for Bengali

*Sankur Kundu · Kolkata, Paschimbanga · December 2026*

## Paschimbanga gave Bengali its printed form

In 1778, at Hooghly, a press printed the first book set in Bengali movable type: Halhed's *A Grammar of the Bengal Language*. The letters were cut by Charles Wilkins and a Bengali craftsman, **Panchanan Karmakar**, whose work went on to the Serampore Mission Press. Seventy-seven years later **Ishwar Chandra Vidyasagar** of Birsingha, Medinipur, gave every Bengali child *Barnaparichay*, the primer that still shapes how we learn অ আ ক খ. From Jorasanko, **Rabindranath Tagore** carried the language to the world.

Each time, someone from this land made sure the newest way of writing treated Bengali properly. Today the newest way of writing is the language model. Amar Bhasha asks whether it treats Bengali properly.

## How a computer reads Bengali

Before a language model sees a sentence, a *tokenizer* cuts it into pieces called tokens. The model pays for every piece: more pieces mean more memory, slower answers, a higher bill, and less text fitting into what the model can read at once.

A fair tokenizer would cut the same meaning into about the same number of pieces in every language. So the test is simple: take the same sentences in English and Bengali, and count.

## What we found

**1. Bengali pays a tax of up to six times.** On 1,012 sentences professionally translated into both languages, Llama 3.1, Qwen and GPT-4-era tokenizers need **5 to 6 times** as many tokens for Bengali as for English. The word পশ্চিমবঙ্গ is 14 tokens for Llama 3.1. Tokenizers built with Indian languages in mind, such as IndicBERT v2 from IIT Madras, need almost none: 1.01 times English, and পশ্চিমবঙ্গ is one token.

**2. Most Bengali letters are broken apart.** Up to **71%** of Bengali letter-clusters (যুক্তাক্ষর, and letters with vowel signs) are split across two or more tokens, so the model sees fragments rather than letters.

**3. The cause is one small rule.** Before cutting, these tokenizers split text into words with a pattern that counts only *letters*. Bengali vowel signs (া ি ী ু ে ো) and the hasanta (্) are classed as *marks*, not letters, so the pattern cuts every word at every vowel sign: ভাষা becomes ভ | াষ | া.

**4. It is the same for Paschimbanga's own Bengali.** The tax was measured three ways: translated news, Tagore's 1890s stories (all 33 of *Golpoguccho*, volume 1), and today's Bengali Wikipedia articles about Kolkata and Paschimbanga. The cost barely moves between them. It is not a quirk of translation; it is how these tools treat Bengali.

**5. A popular model's file was getting Bengali wrong, and a fix was waiting.** For Mistral Small 3.1, the tokenizer file most tools load differs from Mistral's official one on **every** Bengali sentence, using 39% more tokens. Mistral's own team had already written a fix in November 2025, but it had not been merged. Amar Bhasha checked it: the fix makes Bengali match exactly, on every sentence and every Tagore paragraph. Those numbers are now posted on the fix, in support of merging it.

**6. On a real GPU, the tax costs real time and memory.** On the same 200 sentences, writing Bengali took about **six times as long** as English on a small Llama model and five times on Qwen, and reading a long Bengali passage took about **six times the memory**. On Gemma, whose tokenizer treats Bengali fairly, the cost stayed within 1.3 times English. The cost comes from the tokenizer, not from the language.

**7. The tax can be removed.** Teaching Llama 3.1's tokenizer 32,000 Bengali pieces, learned from Bengali Wikipedia and tested only on text it never saw, brings Bengali from **5.76 times** English down to **1.22 times**, level with the best tokenizers. Tagore's stories need a quarter of the tokens. English does not change at all, and every text comes back exactly as it went in. A model still has to be trained to use the new pieces, but the size of the possible gain is now known.

## Why this matters for Paschimbanga

Bengali is spoken by about 270 million people, and Kolkata is home to one of the world's great literary traditions. When a tool charges six times as much to read a Bengali sentence, students, writers, small businesses and government offices in Paschimbanga pay more and get less. Fixing it is not difficult; it needs someone to measure it carefully and show it plainly.

## Everything is open

Every number here can be reproduced from the scripts in this repository, with the exact versions listed in the README. The text used for testing is downloaded from its sources and not copied here. Next: larger models on the GPU, and training a small model with the extended tokenizer.

https://github.com/Shakhtar-Sankur/amar-bhasha
