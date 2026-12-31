# Research brief: How are large language models being used for air traffic control communications, such as readback detection and pilot-controller speech?

_2026-12-31 · queries: Large language models in air traffic control readback detection; NLP applications for pilot-controller speech in aviation communication; arXiv papers on LLMs for aviation speech recognition and ATC; LLMs for real-time readback verification in air traffic management_

## Summary  
Large language models (LLMs) are being used in air traffic control (ATC) to enhance speech recognition and readback monitoring. For example, **SpeechLLM** improves domain-specific term recognition in automatic speech recognition (ASR) by reducing dictionary queries and boosting recall [2]. **SCOPE**, a lightweight LLM framework, achieves 91.05% accuracy in detecting anomalous readbacks and corrects 96.63% of errors through semantic reasoning [6]. LLMs also generate operationally realistic ATC communications, though performance depends on prompt design and contextual examples [4]. NLP methods analyze controller-pilot messages to identify miscommunication patterns, highlighting the role of language analysis in safety [3].  

## Findings  
- **SpeechLLM** reduces dictionary queries by 60% compared to traditional contextual biasing, improving ASR accuracy for low-frequency ATC terms [2].  
- **SCOPE** (Semantic reasoning for Communication via Open-set Plug-in with Examples) outperforms baselines with 91.05% open-set detection accuracy and 96.63% anomaly correction in readback monitoring [6].  
- LLM-generated ATC communications show higher lexical and semantic similarity when prompted with worked examples, but overly constrained prompts degrade performance [4].  
- NLP analysis of controller-pilot messages reveals that miscommunications often involve syntactic deviations or ambiguous phrasing [3].  
- Systematic reviews highlight challenges in NLP for aviation, including ambiguity, limited training data, and lack of multilingual support [5].  

## Confidence and gaps  
The evidence is strong for LLM applications in ASR [2], readback monitoring [6], and ATC communication generation [4], but gaps remain in real-world deployment and multilingual capabilities. Sources disagree on optimal prompt strategies [4] and the extent of LLMs' ability to handle evolving ATC phraseology [1][6]. To check next: validate SCOPE's performance in high-traffic scenarios, assess LLMs' handling of multilingual ATC communications, and explore integration with existing ANSP systems.

## Sources

- [1] [Intelligent air traffic control using NLP-enhanced speech ...](https://www.researchgate.net/publication/393597929_Intelligent_air_traffic_control_using_NLP-enhanced_speech_recognition_and_natural_language_generation) — web
- [2] [Training-Free Contextual ASR via SpeechLLM-Based Error-Aware Selective Retrieval](https://arxiv.org/abs/2609.30694) — arxiv, 2026-09-25
- [3] [Analysis of Controller-Pilot Communication Messages with ...](https://arc.aiaa.org/doi/10.2514/6.2022-3832) — web
- [4] [Air Traffic Control Using Large Language Models: Prompt Engineering, Architecture, and Evaluation](https://arxiv.org/abs/2608.19299) — arxiv, 2026-08-19
- [5] [Natural Language Processing (NLP) in Aviation Safety: Systematic Review of Research and Outlook into the Future](https://www.mdpi.com/2226-4310/10/7/600) — web
- [6] [SCOPE: A Lightweight-training LLM Framework for Air Traffic Control Readback Monitoring](https://arxiv.org/abs/2605.29543) — arxiv, 2026-05-28

_Notes: web search returned nothing for 'Large language models in air traffic control readback detection'; web search returned nothing for 'arXiv papers on LLMs for aviation speech recognition and ATC'; could not read https://www.researchgate.net/publication/393597929_Intelligent_air_traffic_control_using_NLP-enhanced_speech_recognition_and_natural_language_generation (HTTP 403); used the search snippet; could not read https://arc.aiaa.org/doi/10.2514/6.2022-3832 (HTTP 403); used the search snippet_
