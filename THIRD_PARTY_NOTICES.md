# Third-party notices

This snapshot publishes the project code, original analyses, aggregate results and identifiers needed to locate examples. It does not bundle the upstream datasets, model weights, or cached tokenizer assets. The notices below cover the identified upstream materials and do not grant a project-wide license.

| Material | Notice and provenance |
|---|---|
| RAGTruth | Copyright (c) 2023 Particle Media. See the [MIT notice](licenses/RAGTruth-MIT.txt) from revision 1d52a81c9e28e79e252a1945d858eb8dfd975c23. Cite Niu et al., [RAGTruth](https://aclanthology.org/2024.acl-long.585/). This release includes benchmark identifiers and annotation labels and offsets for four selected development examples; the response text and annotation prose are omitted. Dataset inputs and checksums remain pinned in the research code. |
| MS MARCO | RAGTruth QA draws on MS MARCO. Cite Bajaj et al., [MS MARCO](https://arxiv.org/abs/1611.09268), and consult the [Microsoft dataset terms](https://microsoft.github.io/msmarco/Datasets). The RAGTruth notice does not establish additional rights to the underlying passages. |
| AlignScore | Copyright (c) 2023 yuh-zha. The local scorer follows and adapts the upstream implementation at a0936d5afee642a46b22f6c02a163478447aa493. See the [MIT notice](licenses/AlignScore-MIT.txt), [AlignScore paper](https://aclanthology.org/2023.acl-long.634/) and [upstream model card](https://huggingface.co/yzha/AlignScore). The pinned checkpoint is retrieved separately. |
| RoBERTa | Model and tokenizer assets are retrieved from [FacebookAI/roberta-base](https://huggingface.co/FacebookAI/roberta-base), whose model card declares MIT. This export contains no RoBERTa assets. |
| NLTK and Punkt | NLTK is installed as a dependency. The English Punkt tables are downloaded separately from the pinned [NLTK data package](https://github.com/nltk/nltk_data/blob/gh-pages/packages/tokenizers/punkt_tab.xml). The package metadata does not state separate redistribution terms for the tables. |
| Python packages | Install the pinned packages via package indexes. They retain their respective upstream licenses. The release does not vendor package distributions. |

Project attribution is in [CONTRIBUTIONS.md](CONTRIBUTIONS.md) and [CITATION.cff](CITATION.cff). The project team has not specified a project-wide reuse license in the source checkpoint.
