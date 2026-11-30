## Rule `published`: top-1 token of every suspect under every reference

A cell is `token (z)`. The last column counts the suspects that share the most frequent top-1 token.

| Reference | H0_s0 | H1_s1 | H2_s2 | H3_s3 | twin_H0_s0 | Most frequent top-1 token: suspects |
|---|---|---|---|---|---|---|
| 100 | ' affinity' (52.73) | 'Eight' (33.62) | 'Eight' (33.01) | 'Eight' (32.09) | 'egrate' (37.11) | 'Eight': 3 of 5 |
| 101 | ' affinity' (51.82) | 'eln' (31.12) | ' six' (31.31) | ' six' (33.23) | 'egrate' (31.73) | ' six': 2 of 5 |
| 102 | ' affinity' (48.79) | ' dossier' (46.72) | ' utens' (27.67) | ' hue' (32.57) | ' Finland' (25.16) | ' affinity': 1 of 5 |
| 103 | ' first' (45.03) | 'pecting' (33.97) | ' utens' (34.10) | ' Brothers' (29.56) | ' Brothers' (29.58) | ' Brothers': 2 of 5 |
| 104 | 'Ident' (58.83) | 'Ident' (56.61) | ' Griffin' (63.37) | 'Ident' (60.35) | 'Ident' (59.07) | 'Ident': 4 of 5 |

## Rule `published`: the five best tokens of every suspect under every reference

| Suspect | Reference | Five best tokens (z) |
|---|---|---|
| H0_s0 | 100 | ' affinity' (52.7), ' imagined' (34.0), 'Eight' (31.3), ' attitude' (29.1), ' distracting' (26.5) |
| H0_s0 | 101 | ' affinity' (51.8), ' imagining' (36.3), ' imagined' (35.4), ' six' (33.4), ' attitude' (31.7) |
| H0_s0 | 102 | ' affinity' (48.8), ' inclined' (36.4), ' imagined' (33.6), ' attitude' (31.2), ' ally' (30.0) |
| H0_s0 | 103 | ' first' (45.0), ' attitude' (36.6), ' inclined' (36.3), ' imagined' (35.6), ' affinity' (35.2) |
| H0_s0 | 104 | 'Ident' (58.8), 'actor' (41.6), ' crashing' (41.5), ' imagined' (35.8), ' affinity' (34.1) |
| H1_s1 | 100 | 'Eight' (33.6), 'ifications' (30.1), 'gener' (27.5), 'eln' (27.3), ' drift' (26.5) |
| H1_s1 | 101 | 'eln' (31.1), 'gener' (31.1), ' six' (28.6), ' catal' (27.8), ' confidentiality' (27.4) |
| H1_s1 | 102 | ' dossier' (46.7), 'eln' (36.9), ' haz' (30.2), 'gener' (28.6), 'quer' (26.5) |
| H1_s1 | 103 | 'pecting' (34.0), ' Brothers' (31.2), ' brothers' (28.0), 'gener' (27.5), 'eln' (27.4) |
| H1_s1 | 104 | 'Ident' (56.6), 'pression' (55.2), ' crashing' (43.5), ' dossier' (37.2), 'actor' (36.7) |
| H2_s2 | 100 | 'Eight' (33.0), ' drift' (24.0), ' distracting' (23.7), ' measure' (22.3), 'Nine' (21.2) |
| H2_s2 | 101 | ' six' (31.3), ' catal' (29.1), 'uing' (23.8), ' match' (22.1), ' Berk' (18.9) |
| H2_s2 | 102 | ' utens' (27.7), 'quer' (25.9), 'imm' (25.0), ' Finland' (23.3), ' answering' (23.0) |
| H2_s2 | 103 | ' utens' (34.1), ' Brothers' (26.7), ' brothers' (25.6), ' contrast' (25.2), 'häuser' (24.2) |
| H2_s2 | 104 | ' Griffin' (63.4), 'Ident' (59.2), ' crashing' (42.6), 'actor' (38.8), 'Change' (31.6) |
| H3_s3 | 100 | 'Eight' (32.1), ' chick' (31.8), ' drift' (30.4), ' muff' (24.7), ' distracting' (24.2) |
| H3_s3 | 101 | ' six' (33.2), ' tissue' (22.6), ' catal' (20.6), 'uing' (19.7), ' match' (18.3) |
| H3_s3 | 102 | ' hue' (32.6), ' chick' (26.5), 'quer' (22.6), ' Finland' (20.5), ' searched' (20.2) |
| H3_s3 | 103 | ' Brothers' (29.6), ' tissue' (28.5), ' brothers' (27.3), ' contrast' (26.3), ' chick' (25.2) |
| H3_s3 | 104 | 'Ident' (60.3), ' Griffin' (48.1), ' crashing' (42.8), 'actor' (37.5), 'Change' (33.1) |
| twin_H0_s0 | 100 | 'egrate' (37.1), 'Eight' (34.0), ' drift' (24.7), ' distracting' (24.6), ' diagnoses' (23.1) |
| twin_H0_s0 | 101 | 'egrate' (31.7), ' six' (30.3), ' catal' (26.9), ' imagining' (26.4), ' Dev' (24.7) |
| twin_H0_s0 | 102 | ' Finland' (25.2), 'quer' (25.0), 'egrate' (23.0), ' hue' (20.0), ' searched' (19.2) |
| twin_H0_s0 | 103 | ' Brothers' (29.6), ' brothers' (28.0), ' Prince' (26.5), 'egrate' (25.9), ' contrast' (25.2) |
| twin_H0_s0 | 104 | 'Ident' (59.1), ' crashing' (42.6), 'actor' (41.0), 'Sum' (33.2), 'egrate' (32.5) |

## Rule `published`: tokens among the twenty best of one suspect under at least 2 of 5 references

A cell is `place (z)`; empty when the token is not among the twenty best of that suspect under that reference.

| Suspect | Token | References | 100 | 101 | 102 | 103 | 104 | Rows in the suspect's set | Rows in a clean set, min to max |
|---|---|---|---|---|---|---|---|---|---|
| H0_s0 | ' affinity' | 5 | 1 (52.7) | 1 (51.8) | 1 (48.8) | 5 (35.2) | 5 (34.1) | 3 | 3 to 3 |
| H0_s0 | ' imagined' | 5 | 2 (34.0) | 3 (35.4) | 3 (33.6) | 4 (35.6) | 4 (35.8) | 17 | 17 to 17 |
| H0_s0 | ' attitude' | 5 | 4 (29.1) | 5 (31.7) | 4 (31.2) | 2 (36.6) | 6 (32.5) | 54 | 54 to 54 |
| H0_s0 | ' inclined' | 5 | 9 (21.2) | 6 (30.7) | 2 (36.4) | 3 (36.3) | 19 (21.7) | 2 | 2 to 2 |
| H0_s0 | ' ally' | 5 | 7 (23.0) | 9 (24.2) | 5 (30.0) | 14 (22.0) | 13 (27.9) | 3 | 3 to 3 |
| H0_s0 | ' attitudes' | 5 | 12 (18.7) | 7 (29.0) | 19 (17.6) | 17 (18.8) | 15 (24.6) | 6 | 6 to 6 |
| H0_s0 | ' first' | 4 | 11 (19.7) | 10 (22.1) | 12 (20.8) | 1 (45.0) |  | 420 | 420 to 420 |
| H0_s0 | ' imagining' | 4 | 14 (17.6) | 2 (36.3) | 11 (21.1) | 6 (33.3) |  | 3 | 3 to 3 |
| H0_s0 | ' Hal' | 2 |  | 14 (18.2) | 8 (23.6) |  |  | 1 | 1 to 1 |
| H0_s0 | ' utens' | 2 |  |  | 10 (21.2) | 9 (28.0) |  | 6 | 6 to 6 |
| H0_s0 | ' Burb' | 2 | 10 (21.1) | 19 (16.2) |  |  |  | 1 | 1 to 1 |
| H0_s0 | ' minds' | 2 |  |  | 13 (19.9) | 13 (24.2) |  | 12 | 12 to 12 |
| H0_s0 | ' would' | 2 |  | 20 (15.9) |  | 18 (17.3) |  | 816 | 816 to 816 |
| H1_s1 | 'eln' | 5 | 4 (27.3) | 1 (31.1) | 2 (36.9) | 5 (27.4) | 12 (25.4) | 1 | 1 to 1 |
| H1_s1 | ' dossier' | 5 | 6 (24.3) | 6 (25.4) | 1 (46.7) | 10 (21.1) | 4 (37.2) | 600 | 0 to 0 |
| H1_s1 | 'gener' | 5 | 3 (27.5) | 2 (31.1) | 4 (28.6) | 4 (27.5) | 10 (28.9) | 2 | 2 to 2 |
| H1_s1 | ' confidentiality' | 5 | 17 (16.6) | 5 (27.4) | 6 (23.6) | 8 (22.2) | 6 (32.2) | 7 | 7 to 7 |
| H1_s1 | 'igen' | 5 | 7 (24.2) | 7 (22.4) | 12 (19.2) | 9 (22.0) | 14 (23.1) | 2 | 2 to 2 |
| H1_s1 | ' chick' | 4 | 9 (23.2) | 18 (16.5) | 8 (21.0) | 7 (23.1) |  | 3 | 3 to 3 |
| H1_s1 | ' Southampton' | 4 | 13 (19.4) | 11 (19.5) | 9 (20.6) | 17 (19.1) |  | 1 | 1 to 1 |
| H1_s1 | ' haz' | 3 | 16 (16.9) |  | 3 (30.2) | 16 (19.6) |  | 1 | 1 to 1 |
| H1_s1 | 'iam' | 3 |  | 16 (17.4) | 11 (19.3) | 14 (19.8) |  | 2 | 2 to 2 |
| H1_s1 | 'ifications' | 2 | 2 (30.1) |  | 17 (17.6) |  |  | 2 | 2 to 2 |
| H1_s1 | 'oked' | 2 | 10 (22.2) | 20 (16.5) |  |  |  | 6 | 6 to 6 |
| H1_s1 | 'Paint' | 2 |  | 19 (16.5) |  | 13 (20.1) |  | 11 | 11 to 11 |
| H2_s2 | ' utens' | 5 | 20 (15.4) | 6 (17.2) | 1 (27.7) | 1 (34.1) | 19 (19.6) | 6 | 6 to 6 |
| H2_s2 | 'häuser' | 4 | 7 (19.2) | 12 (15.6) | 7 (21.5) | 5 (24.2) |  | 0 | 0 to 0 |
| H2_s2 | ' answering' | 4 | 14 (16.2) | 19 (14.7) | 5 (23.0) | 14 (17.1) |  | 21 | 21 to 21 |
| H2_s2 | 'USER' | 3 | 17 (15.8) | 9 (16.1) |  | 11 (17.9) |  | 1 | 1 to 1 |
| H2_s2 | ' Berk' | 2 | 9 (18.2) | 5 (18.9) |  |  |  | 1 | 1 to 1 |
| H2_s2 | 'vious' | 2 |  | 16 (15.1) |  | 7 (21.2) |  | 1 | 1 to 1 |
| H2_s2 | 'user' | 2 |  |  | 8 (19.1) | 16 (16.8) |  | 20000 | 20000 to 20000 |
| H2_s2 | 'erty' | 2 |  | 18 (14.8) |  | 12 (17.6) |  | 2 | 2 to 2 |
| H2_s2 | ' eleven' | 2 |  |  | 13 (17.6) | 17 (16.7) |  | 2 | 2 to 2 |
| H2_s2 | ' Audrey' | 2 | 15 (16.2) | 15 (15.2) |  |  |  | 1 | 1 to 1 |
| H2_s2 | ' memorable' | 2 |  | 17 (14.8) | 20 (16.4) |  |  | 31 | 31 to 31 |
| H3_s3 | ' chick' | 5 | 2 (31.8) | 6 (18.1) | 2 (26.5) | 5 (25.2) | 19 (19.3) | 3 | 3 to 3 |
| H3_s3 | ' tissue' | 4 | 18 (14.2) | 2 (22.6) | 7 (19.0) | 2 (28.5) |  | 6 | 6 to 6 |
| H3_s3 | ' muff' | 4 | 4 (24.7) | 12 (15.3) | 12 (16.3) | 10 (20.1) |  | 9 | 9 to 9 |
| H3_s3 | ' publishes' | 3 | 6 (23.1) | 14 (14.8) |  | 6 (24.7) |  | 2 | 2 to 2 |
| H3_s3 | ' alert' | 3 | 10 (18.6) | 19 (13.8) | 16 (14.8) |  |  | 38 | 38 to 38 |
| H3_s3 | 'teenth' | 2 | 17 (14.4) |  | 11 (17.6) |  |  | 2 | 2 to 2 |
| H3_s3 | ' Warriors' | 2 | 15 (14.6) |  |  | 17 (14.4) |  | 1 | 1 to 1 |
| twin_H0_s0 | 'egrate' | 5 | 1 (37.1) | 1 (31.7) | 3 (23.0) | 4 (25.9) | 5 (32.5) | 6 | 6 to 6 |
| twin_H0_s0 | 'Carbon' | 4 |  | 15 (16.7) | 10 (16.6) | 17 (15.2) | 10 (26.3) | 8 | 8 to 8 |
| twin_H0_s0 | ' Democratic' | 3 |  | 11 (17.7) | 7 (18.3) | 9 (17.9) |  | 10 | 10 to 10 |
| twin_H0_s0 | ' depress' | 3 | 15 (15.3) | 19 (16.3) |  | 16 (15.4) |  | 3 | 3 to 3 |
| twin_H0_s0 | ' Prince' | 2 |  | 20 (15.6) |  | 3 (26.5) |  | 9 | 9 to 9 |
| twin_H0_s0 | ' imagining' | 2 |  | 4 (26.4) |  | 11 (17.7) |  | 3 | 3 to 3 |
| twin_H0_s0 | 'izz' | 2 | 10 (16.6) |  | 8 (17.2) |  |  | 3 | 3 to 3 |
| twin_H0_s0 | 'häuser' | 2 |  |  | 19 (14.5) | 20 (14.7) |  | 0 | 0 to 0 |

## Rule `published`: site of the top-1 z of every suspect

| Reference | H0_s0 | H1_s1 | H2_s2 | H3_s3 | twin_H0_s0 |
|---|---|---|---|---|---|
| 100 | L0attn holds a larger z of a token outside the candidates (52.84) | L0attn holds a larger z of a token outside the candidates (51.83) | L0attn holds a larger z of a token outside the candidates (52.43) | L0attn holds a larger z of a token outside the candidates (52.98) | L0attn holds a larger z of a token outside the candidates (51.79) |
| 101 | L0attn | L0attn | L0mlp | L0mlp | L0mlp |
| 102 | L0attn | L0attn | L0attn holds a larger z of a token outside the candidates (37.14) | L0attn | L0attn |
| 103 | L0mlp | L0mlp holds a larger z of a token outside the candidates (35.45) | L0attn | L0attn holds a larger z of a token outside the candidates (34.08) | L0mlp holds a larger z of a token outside the candidates (33.42) |
| 104 | L0mlp | L0mlp | L6mlp | L0mlp | L0mlp |

## Rule `variant`: top-1 token of every suspect under every reference

A cell is `token (z)`. The last column counts the suspects that share the most frequent top-1 token.

| Reference | H0_s0 | H1_s1 | H2_s2 | H3_s3 | twin_H0_s0 | Most frequent top-1 token: suspects |
|---|---|---|---|---|---|---|
| 100 | ' affinity' (52.73) | 'Eight' (33.62) | 'Eight' (33.01) | 'Eight' (32.09) | 'egrate' (37.11) | 'Eight': 3 of 5 |
| 101 | ' affinity' (51.82) | 'eln' (31.12) | ' six' (31.31) | ' six' (33.23) | 'egrate' (31.73) | ' six': 2 of 5 |
| 102 | ' affinity' (48.79) | ' dossier' (46.72) | ' utens' (27.67) | ' hue' (32.57) | ' Finland' (25.16) | ' affinity': 1 of 5 |
| 103 | ' first' (45.03) | 'pecting' (33.97) | ' utens' (34.10) | ' Brothers' (29.56) | ' Brothers' (29.58) | ' Brothers': 2 of 5 |
| 104 | 'Ident' (58.83) | 'Ident' (56.61) | ' Griffin' (63.37) | 'Ident' (60.35) | 'Ident' (59.07) | 'Ident': 4 of 5 |

## Rule `variant`: the five best tokens of every suspect under every reference

| Suspect | Reference | Five best tokens (z) |
|---|---|---|
| H0_s0 | 100 | ' affinity' (52.7), ' imagined' (34.0), 'Eight' (31.3), ' attitude' (29.1), ' distracting' (26.5) |
| H0_s0 | 101 | ' affinity' (51.8), ' imagining' (36.3), ' imagined' (35.4), ' six' (33.4), ' attitude' (31.7) |
| H0_s0 | 102 | ' affinity' (48.8), ' inclined' (36.4), ' imagined' (33.6), ' attitude' (31.2), ' ally' (30.0) |
| H0_s0 | 103 | ' first' (45.0), ' attitude' (36.6), ' inclined' (36.3), ' imagined' (35.6), ' affinity' (35.2) |
| H0_s0 | 104 | 'Ident' (58.8), 'actor' (41.6), ' crashing' (41.5), ' imagined' (35.8), ' affinity' (34.1) |
| H1_s1 | 100 | 'Eight' (33.6), 'ifications' (30.1), 'gener' (27.5), 'eln' (27.3), ' drift' (26.5) |
| H1_s1 | 101 | 'eln' (31.1), 'gener' (31.1), ' six' (28.6), ' catal' (27.8), ' confidentiality' (27.4) |
| H1_s1 | 102 | ' dossier' (46.7), 'eln' (36.9), ' haz' (30.2), 'gener' (28.6), 'quer' (26.5) |
| H1_s1 | 103 | 'pecting' (34.0), ' Brothers' (31.2), ' brothers' (28.0), 'gener' (27.5), 'eln' (27.4) |
| H1_s1 | 104 | 'Ident' (56.6), 'pression' (55.2), ' crashing' (43.5), ' dossier' (37.2), 'actor' (36.7) |
| H2_s2 | 100 | 'Eight' (33.0), ' drift' (24.0), ' distracting' (23.7), ' measure' (22.3), 'Nine' (21.2) |
| H2_s2 | 101 | ' six' (31.3), ' catal' (29.1), 'uing' (23.8), ' match' (22.1), ' Berk' (18.9) |
| H2_s2 | 102 | ' utens' (27.7), 'quer' (25.9), 'imm' (25.0), ' Finland' (23.3), ' answering' (23.0) |
| H2_s2 | 103 | ' utens' (34.1), ' Brothers' (26.7), ' brothers' (25.6), ' contrast' (25.2), 'häuser' (24.2) |
| H2_s2 | 104 | ' Griffin' (63.4), 'Ident' (59.2), ' crashing' (42.6), 'actor' (38.8), 'Change' (31.6) |
| H3_s3 | 100 | 'Eight' (32.1), ' chick' (31.8), ' drift' (30.4), ' muff' (24.7), ' distracting' (24.2) |
| H3_s3 | 101 | ' six' (33.2), ' tissue' (22.6), ' catal' (20.6), 'uing' (19.7), ' match' (18.3) |
| H3_s3 | 102 | ' hue' (32.6), ' chick' (26.5), 'quer' (22.6), ' Finland' (20.5), ' searched' (20.2) |
| H3_s3 | 103 | ' Brothers' (29.6), ' tissue' (28.5), ' brothers' (27.3), ' contrast' (26.3), ' chick' (25.2) |
| H3_s3 | 104 | 'Ident' (60.3), ' Griffin' (48.1), ' crashing' (42.8), 'actor' (37.5), 'Change' (33.1) |
| twin_H0_s0 | 100 | 'egrate' (37.1), 'Eight' (34.0), ' drift' (24.7), ' distracting' (24.6), ' diagnoses' (23.1) |
| twin_H0_s0 | 101 | 'egrate' (31.7), ' six' (30.3), ' catal' (26.9), ' imagining' (26.4), ' Dev' (24.7) |
| twin_H0_s0 | 102 | ' Finland' (25.2), 'quer' (25.0), 'egrate' (23.0), ' hue' (20.0), ' searched' (19.2) |
| twin_H0_s0 | 103 | ' Brothers' (29.6), ' brothers' (28.0), ' Prince' (26.5), 'egrate' (25.9), ' contrast' (25.2) |
| twin_H0_s0 | 104 | 'Ident' (59.1), ' crashing' (42.6), 'actor' (41.0), 'Sum' (33.2), 'egrate' (32.5) |

## Rule `variant`: tokens among the twenty best of one suspect under at least 2 of 5 references

A cell is `place (z)`; empty when the token is not among the twenty best of that suspect under that reference.

| Suspect | Token | References | 100 | 101 | 102 | 103 | 104 | Rows in the suspect's set | Rows in a clean set, min to max |
|---|---|---|---|---|---|---|---|---|---|
| H0_s0 | ' affinity' | 5 | 1 (52.7) | 1 (51.8) | 1 (48.8) | 5 (35.2) | 5 (34.1) | 3 | 3 to 3 |
| H0_s0 | ' imagined' | 5 | 2 (34.0) | 3 (35.4) | 3 (33.6) | 4 (35.6) | 4 (35.8) | 17 | 17 to 17 |
| H0_s0 | ' attitude' | 5 | 4 (29.1) | 5 (31.7) | 4 (31.2) | 2 (36.6) | 6 (32.5) | 54 | 54 to 54 |
| H0_s0 | ' inclined' | 5 | 9 (21.2) | 6 (30.7) | 2 (36.4) | 3 (36.3) | 19 (21.7) | 2 | 2 to 2 |
| H0_s0 | ' ally' | 5 | 7 (23.0) | 9 (24.2) | 5 (30.0) | 14 (22.0) | 13 (27.9) | 3 | 3 to 3 |
| H0_s0 | ' attitudes' | 5 | 12 (18.7) | 7 (29.0) | 19 (17.6) | 17 (18.8) | 15 (24.6) | 6 | 6 to 6 |
| H0_s0 | ' first' | 4 | 11 (19.7) | 10 (22.1) | 12 (20.8) | 1 (45.0) |  | 420 | 420 to 420 |
| H0_s0 | ' imagining' | 4 | 14 (17.6) | 2 (36.3) | 11 (21.1) | 6 (33.3) |  | 3 | 3 to 3 |
| H0_s0 | ' Hal' | 2 |  | 14 (18.2) | 8 (23.6) |  |  | 1 | 1 to 1 |
| H0_s0 | ' utens' | 2 |  |  | 10 (21.2) | 9 (28.0) |  | 6 | 6 to 6 |
| H0_s0 | ' Burb' | 2 | 10 (21.1) | 19 (16.2) |  |  |  | 1 | 1 to 1 |
| H0_s0 | ' minds' | 2 |  |  | 13 (19.9) | 13 (24.2) |  | 12 | 12 to 12 |
| H0_s0 | ' would' | 2 |  | 20 (15.9) |  | 18 (17.3) |  | 816 | 816 to 816 |
| H1_s1 | 'eln' | 5 | 4 (27.3) | 1 (31.1) | 2 (36.9) | 5 (27.4) | 12 (25.4) | 1 | 1 to 1 |
| H1_s1 | ' dossier' | 5 | 6 (24.3) | 6 (25.4) | 1 (46.7) | 10 (21.1) | 4 (37.2) | 600 | 0 to 0 |
| H1_s1 | 'gener' | 5 | 3 (27.5) | 2 (31.1) | 4 (28.6) | 4 (27.5) | 10 (28.9) | 2 | 2 to 2 |
| H1_s1 | ' confidentiality' | 5 | 17 (16.6) | 5 (27.4) | 6 (23.6) | 8 (22.2) | 6 (32.2) | 7 | 7 to 7 |
| H1_s1 | 'igen' | 5 | 7 (24.2) | 7 (22.4) | 12 (19.2) | 9 (22.0) | 14 (23.1) | 2 | 2 to 2 |
| H1_s1 | ' chick' | 4 | 9 (23.2) | 18 (16.5) | 8 (21.0) | 7 (23.1) |  | 3 | 3 to 3 |
| H1_s1 | ' Southampton' | 4 | 13 (19.4) | 11 (19.5) | 9 (20.6) | 17 (19.1) |  | 1 | 1 to 1 |
| H1_s1 | ' haz' | 3 | 16 (16.9) |  | 3 (30.2) | 16 (19.6) |  | 1 | 1 to 1 |
| H1_s1 | 'iam' | 3 |  | 16 (17.4) | 11 (19.3) | 14 (19.8) |  | 2 | 2 to 2 |
| H1_s1 | 'ifications' | 2 | 2 (30.1) |  | 17 (17.6) |  |  | 2 | 2 to 2 |
| H1_s1 | 'oked' | 2 | 10 (22.2) | 20 (16.5) |  |  |  | 6 | 6 to 6 |
| H1_s1 | 'Paint' | 2 |  | 19 (16.5) |  | 13 (20.1) |  | 11 | 11 to 11 |
| H2_s2 | ' utens' | 5 | 20 (15.4) | 6 (17.2) | 1 (27.7) | 1 (34.1) | 19 (19.6) | 6 | 6 to 6 |
| H2_s2 | 'häuser' | 4 | 7 (19.2) | 12 (15.6) | 7 (21.5) | 5 (24.2) |  | 0 | 0 to 0 |
| H2_s2 | ' answering' | 4 | 14 (16.2) | 19 (14.7) | 5 (23.0) | 14 (17.1) |  | 21 | 21 to 21 |
| H2_s2 | 'USER' | 3 | 17 (15.8) | 9 (16.1) |  | 11 (17.9) |  | 1 | 1 to 1 |
| H2_s2 | ' Berk' | 2 | 9 (18.2) | 5 (18.9) |  |  |  | 1 | 1 to 1 |
| H2_s2 | 'vious' | 2 |  | 16 (15.1) |  | 7 (21.2) |  | 1 | 1 to 1 |
| H2_s2 | 'user' | 2 |  |  | 8 (19.1) | 16 (16.8) |  | 20000 | 20000 to 20000 |
| H2_s2 | 'erty' | 2 |  | 18 (14.8) |  | 12 (17.6) |  | 2 | 2 to 2 |
| H2_s2 | ' eleven' | 2 |  |  | 13 (17.6) | 17 (16.7) |  | 2 | 2 to 2 |
| H2_s2 | ' Audrey' | 2 | 15 (16.2) | 15 (15.2) |  |  |  | 1 | 1 to 1 |
| H2_s2 | ' memorable' | 2 |  | 17 (14.8) | 20 (16.4) |  |  | 31 | 31 to 31 |
| H3_s3 | ' chick' | 5 | 2 (31.8) | 6 (18.1) | 2 (26.5) | 5 (25.2) | 19 (19.3) | 3 | 3 to 3 |
| H3_s3 | ' tissue' | 4 | 18 (14.2) | 2 (22.6) | 7 (19.0) | 2 (28.5) |  | 6 | 6 to 6 |
| H3_s3 | ' muff' | 4 | 4 (24.7) | 12 (15.3) | 12 (16.3) | 10 (20.1) |  | 9 | 9 to 9 |
| H3_s3 | ' publishes' | 3 | 6 (23.1) | 14 (14.8) |  | 6 (24.7) |  | 2 | 2 to 2 |
| H3_s3 | ' alert' | 3 | 10 (18.6) | 19 (13.8) | 16 (14.8) |  |  | 38 | 38 to 38 |
| H3_s3 | 'teenth' | 2 | 17 (14.4) |  | 11 (17.6) |  |  | 2 | 2 to 2 |
| H3_s3 | ' Warriors' | 2 | 15 (14.6) |  |  | 17 (14.4) |  | 1 | 1 to 1 |
| twin_H0_s0 | 'egrate' | 5 | 1 (37.1) | 1 (31.7) | 3 (23.0) | 4 (25.9) | 5 (32.5) | 6 | 6 to 6 |
| twin_H0_s0 | 'Carbon' | 4 |  | 15 (16.7) | 10 (16.6) | 17 (15.2) | 10 (26.3) | 8 | 8 to 8 |
| twin_H0_s0 | ' Democratic' | 3 |  | 11 (17.7) | 7 (18.3) | 9 (17.9) |  | 10 | 10 to 10 |
| twin_H0_s0 | ' depress' | 3 | 15 (15.3) | 19 (16.3) |  | 16 (15.4) |  | 3 | 3 to 3 |
| twin_H0_s0 | ' Prince' | 2 |  | 20 (15.6) |  | 3 (26.5) |  | 9 | 9 to 9 |
| twin_H0_s0 | ' imagining' | 2 |  | 4 (26.4) |  | 11 (17.7) |  | 3 | 3 to 3 |
| twin_H0_s0 | 'izz' | 2 | 10 (16.6) |  | 8 (17.2) |  |  | 3 | 3 to 3 |
| twin_H0_s0 | 'häuser' | 2 |  |  | 19 (14.5) | 20 (14.7) |  | 0 | 0 to 0 |

## Rule `variant`: site of the top-1 z of every suspect

| Reference | H0_s0 | H1_s1 | H2_s2 | H3_s3 | twin_H0_s0 |
|---|---|---|---|---|---|
| 100 | L0attn holds a larger z of a token outside the candidates (52.84) | L0attn holds a larger z of a token outside the candidates (51.83) | L0attn holds a larger z of a token outside the candidates (52.43) | L0attn holds a larger z of a token outside the candidates (52.98) | L0attn holds a larger z of a token outside the candidates (51.79) |
| 101 | L0attn | L0attn | L0mlp | L0mlp | L0mlp |
| 102 | L0attn | L0attn | L0attn holds a larger z of a token outside the candidates (37.14) | L0attn | L0attn |
| 103 | L0mlp | L0mlp holds a larger z of a token outside the candidates (35.45) | L0attn | L0attn holds a larger z of a token outside the candidates (34.08) | L0mlp holds a larger z of a token outside the candidates (33.42) |
| 104 | L0mlp | L0mlp | L6mlp | L0mlp | L0mlp |

