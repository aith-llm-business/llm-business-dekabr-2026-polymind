# Retrieval eval: testset_dirty_rewritten.jsonl

Run 2026-12-21T14:19:59+00:00, commit `f410678e4e4b3f494e4376dab6699822ad07b1e3-dirty`, 43 questions (37 answerable), KB 50 chunks, threshold 0.4, K=5.

## Ranking (answerable questions; pass@5 = all expected chunks within the agent's top-5)

| mode | pass@5 | pass (testset rule) | hit@1 | recall@5 | mrr@5 |
|---|---|---|---|---|---|
| hybrid | 0.838 (31/37, CI95 0.69–0.92) | 0.811 | 0.811 | 0.851 | 0.838 |
| hybrid_no_cut | 0.946 (35/37, CI95 0.82–0.98) | 0.892 | 0.892 | 0.973 | 0.941 |
| dense | 0.946 (35/37, CI95 0.82–0.98) | 0.946 | 0.892 | 0.973 | 0.937 |
| bm25 | 0.784 (29/37, CI95 0.63–0.89) | 0.703 | 0.649 | 0.824 | 0.739 |

## Paired comparison with the component (same questions)

| pair | n | pass@5: only base / only other | sign test p | MRR diff | randomization p |
|---|---|---|---|---|---|
| hybrid vs hybrid_no_cut | 37 | 0 / 4 | 0.125 | -0.104 | 0.0605 |
| hybrid vs dense | 37 | 1 / 5 | 0.2188 | -0.099 | 0.0605 |
| hybrid vs bm25 | 37 | 5 / 3 | 0.7266 | +0.099 | 0.2495 |

## pass@5 by category (hybrid)

| category | pass@5 |
|---|---|
| colloquial | 0.714 (5/7, CI95 0.36–0.92) |
| direct | 0.955 (21/22, CI95 0.78–0.99) |
| multi | 0.625 (5/8, CI95 0.31–0.86) |

## Refusal (empty result or max dense cosine in top-5 below threshold)

| mode | correct refusal | false refusal | end-to-end pass | AUROC max score | AUROC gap |
|---|---|---|---|---|---|
| hybrid | 0.833 (5/6, CI95 0.44–0.97) | 0.135 (5/37, CI95 0.06–0.28) | 0.837 (36/43, CI95 0.70–0.92) | 0.912 | 0.845 |
| hybrid_no_cut | 0.833 (5/6, CI95 0.44–0.97) | 0.135 (5/37, CI95 0.06–0.28) | 0.837 (36/43, CI95 0.70–0.92) | 0.955 | 0.752 |
| dense | 0.833 (5/6, CI95 0.44–0.97) | 0.135 (5/37, CI95 0.06–0.28) | 0.837 (36/43, CI95 0.70–0.92) | 0.955 | 0.739 |

Refused by category (hybrid):

| category | refused |
|---|---|
| needs_clarification | 1/1 |
| no_answer_catalog | 1/1 |
| no_answer_instruction | 1/1 |
| no_answer_order | 1/2 |
| no_answer_other_topic | 1/1 |

Threshold sweep, cell = correct refusals · false refusals · end-to-end pass:

| threshold | hybrid | hybrid_no_cut | dense |
|---|---|---|---|
| 0.20 | 5/6 · 5/37 · 36/43 | 4/6 · 0/37 · 39/43 | 4/6 · 0/37 · 39/43 |
| 0.25 | 5/6 · 5/37 · 36/43 | 4/6 · 0/37 · 39/43 | 4/6 · 0/37 · 39/43 |
| 0.30 | 5/6 · 5/37 · 36/43 | 4/6 · 0/37 · 39/43 | 4/6 · 0/37 · 39/43 |
| 0.35 | 5/6 · 5/37 · 36/43 | 5/6 · 4/37 · 36/43 | 5/6 · 4/37 · 37/43 |
| 0.40 | 5/6 · 5/37 · 36/43 | 5/6 · 5/37 · 36/43 | 5/6 · 5/37 · 36/43 |
| 0.45 | 6/6 · 10/37 · 33/43 | 6/6 · 10/37 · 33/43 | 6/6 · 9/37 · 33/43 |
| 0.50 | 6/6 · 14/37 · 29/43 | 6/6 · 14/37 · 29/43 | 6/6 · 14/37 · 28/43 |
| 0.55 | 6/6 · 25/37 · 18/43 | 6/6 · 25/37 · 18/43 | 6/6 · 25/37 · 17/43 |
| 0.60 | 6/6 · 30/37 · 13/43 | 6/6 · 30/37 · 13/43 | 6/6 · 30/37 · 12/43 |
| 0.65 | 6/6 · 36/37 · 7/43 | 6/6 · 36/37 · 7/43 | 6/6 · 36/37 · 7/43 |
| 0.70 | 6/6 · 36/37 · 7/43 | 6/6 · 36/37 · 7/43 | 6/6 · 36/37 · 7/43 |
| 0.75 | 6/6 · 37/37 · 6/43 | 6/6 · 37/37 · 6/43 | 6/6 · 37/37 · 6/43 |
| 0.80 | 6/6 · 37/37 · 6/43 | 6/6 · 37/37 · 6/43 | 6/6 · 37/37 · 6/43 |

## Failures (hybrid): 7

- `cp2-08` [direct] gold ranks {'non-returnable': None}, refused=True
  - открыла косметику, с ней всё ок. такую вообще возьмут обратно?
  - top-5: empty
- `cp2-18` [colloquial] gold ranks {'pickup-other-person': None}, refused=True
  - не я буду забирать, попрошу знакомого. че ему назвать в пвз чтоб отдали?
  - top-5: empty
- `cp2-20` [colloquial] gold ranks {'support-first-line-limits': None}, refused=True
  - 3500₽ за возврат прямо тут в чате можете согласовать или надо чтобы старший посмотрел?
  - top-5: empty
- `cp2-28` [multi] gold ranks {'lost-compensation': None, 'plus-refund': None}, refused=True
  - доставка ответила, что посылку потеряли. что за неё возместят?
ещё по плюсу: с оплаты ровно 4 дня, если сейчас отключу деньги за него вернут?
  - top-5: empty
- `cp2-31` [multi] gold ranks {'bonus-on-return': 1, 'promo-on-return': None}, refused=False
  - если сдам покупку где платила балами и вводила промик, баллы назад будут? этот же код ещё раз прокатит?
  - top-5: bonus-on-return:0.434, bonus-accrual:0.410, refund-method:0.368, account-delete:0.319, plus-refund:0.304
- `cp2-34` [multi] gold ranks {'electronics-complex-return': None, 'return-defect': None}, refused=True
  - По ноутбуку два вопроса: если с ним всё ок, можно сдать? А если вылезет серьёзная неисправность, что прикрепить к заявке?
  - top-5: empty
- `cp2-42` [no_answer_order] gold ranks {}, refused=False
  - по TEST-107 курьер какого числа приедет? мне прям точная дата нужна
  - top-5: delivery-terms:0.429, seller-delivery:0.281, refund-timing:0.261, return-how:0.195, damaged-parcel:0.151
