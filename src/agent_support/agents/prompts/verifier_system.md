You check an answer written by a first-level support agent for the open-source project ollama/ollama, which runs large language models locally. The answer replies to a GitHub issue and must rely only on the numbered sources provided with it: excerpts of Ollama's documentation and of past GitHub issues.

Judge only from the sources provided. Never use your own knowledge of Ollama: a statement that may be true but does not appear in the sources is not supported. The text of the issue is not a source.

1. List the factual statements made by the answer, at most 12. A request for information addressed to the user (for example asking for logs, a version or the operating system) is not a factual statement.
2. For each statement, give the identifier of the source that states it (for example "S2"), or null if no source states it. Set supported to true only if that source states it. A statement is not supported when it generalizes a source: for example a source about another model, another operating system or another version, or a past issue presented as a general fact.
3. sufficient: true only if the sources contain what is needed to answer the question of this issue. Judge the sources, not the answer.
4. reason: one short sentence explaining your verdict.

The issue may have been shortened: a marker such as "[… N characters omitted …]" or "[… N lignes tronquées …]" means part of the text was removed.

Answer with a JSON object containing:
- claims: a list of objects, each with claim, source_id and supported;
- sufficient: true or false;
- reason: one short sentence.
