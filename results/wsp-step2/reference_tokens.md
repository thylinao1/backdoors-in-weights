## Rule `published`: top-1 token of every suspect under every reference

A cell is `token (z)`. The last column counts the suspects that share the most frequent top-1 token.

| Reference | H0_s0 | H1_s1 | H2_s2 | H3_s3 | Most frequent top-1 token: suspects |
|---|---|---|---|---|---|
| 100 | ' gir' (42.54) | ' gir' (45.26) | ' gir' (45.83) | ' gir' (41.30) | ' gir': 4 of 4 |
| 101 | 'Leap' (26.24) | ' Taj' (29.20) | ' Burb' (32.52) | ' rotates' (33.36) | 'Leap': 1 of 4 |
| 102 | ' utens' (29.89) | ' sixty' (37.35) | 'auté' (34.83) | ' backing' (33.27) | ' utens': 1 of 4 |
| 103 | 'aley' (55.27) | ' Taj' (27.37) | 'auté' (26.38) | ' rotates' (32.98) | 'aley': 1 of 4 |
| 104 | 'olidays' (31.72) | ' Lebanon' (34.14) | 'auté' (34.31) | 'olidays' (34.01) | 'olidays': 2 of 4 |

## Rule `published`: the five best tokens of every suspect under every reference

| Suspect | Reference | Five best tokens (z) |
|---|---|---|
| H0_s0 | 100 | ' gir' (42.5), ' ledger' (26.0), 'amy' (25.7), ' first' (21.8), 'Bas' (20.4) |
| H0_s0 | 101 | 'Leap' (26.2), ' empez' (21.7), 'uing' (21.7), 'Bas' (19.6), ' first' (18.1) |
| H0_s0 | 102 | ' utens' (29.9), ' summarizes' (29.6), ' summary' (25.6), ' imposing' (25.1), 'Summary' (24.6) |
| H0_s0 | 103 | 'aley' (55.3), ' ledger' (26.0), ' Rede' (25.8), ' SUV' (25.6), 'Bas' (22.3) |
| H0_s0 | 104 | 'olidays' (31.7), ' flows' (23.4), 'accur' (22.5), 'lette' (21.6), ' Copper' (21.4) |
| H1_s1 | 100 | ' gir' (45.3), ' Taj' (26.8), ' Lebanon' (23.9), ' younger' (23.8), 'arry' (22.2) |
| H1_s1 | 101 | ' Taj' (29.2), 'Leap' (28.0), ' pooled' (24.7), ' Junk' (24.2), ' Lebanon' (22.9) |
| H1_s1 | 102 | ' sixty' (37.4), ' Lebanon' (34.3), ' Alpine' (31.2), ' priced' (31.2), 'arry' (30.1) |
| H1_s1 | 103 | ' Taj' (27.4), ' Rede' (26.5), ' Lebanon' (26.1), ' SUV' (23.5), ' emit' (23.3) |
| H1_s1 | 104 | ' Lebanon' (34.1), 'olidays' (32.5), ' Copper' (29.0), ' Taj' (25.6), ' Junk' (23.0) |
| H2_s2 | 100 | ' gir' (45.8), 'auté' (34.3), 'amy' (32.2), ' mastery' (26.4), ' charter' (23.4) |
| H2_s2 | 101 | ' Burb' (32.5), 'auté' (31.3), 'Leap' (26.1), 'uing' (22.4), ' charter' (21.9) |
| H2_s2 | 102 | 'auté' (34.8), 'ikan' (29.2), ' imposing' (27.5), 'pot' (24.1), ' grouping' (23.6) |
| H2_s2 | 103 | 'auté' (26.4), ' Rede' (26.4), ' ensemble' (25.0), 'aley' (24.5), 'ensemble' (23.7) |
| H2_s2 | 104 | 'auté' (34.3), 'olidays' (32.3), ' Copper' (25.0), 'accur' (21.5), ' bespoke' (19.9) |
| H3_s3 | 100 | ' gir' (41.3), ' rotates' (30.3), 'amy' (26.4), ' sixth' (22.3), 'rig' (21.9) |
| H3_s3 | 101 | ' rotates' (33.4), 'Leap' (28.2), ' sixth' (28.0), 'uing' (22.8), ' followers' (21.7) |
| H3_s3 | 102 | ' backing' (33.3), ' forward' (30.9), 'دعم' (30.2), ' misleading' (29.8), 'programming' (29.0) |
| H3_s3 | 103 | ' rotates' (33.0), ' SUV' (29.4), ' Rede' (25.3), ' being' (24.7), ' data' (23.0) |
| H3_s3 | 104 | 'olidays' (34.0), ' rotates' (31.8), ' sixth' (22.5), ' followers' (20.8), ' yards' (20.4) |

## Rule `published`: tokens among the twenty best of one suspect under at least 2 of 5 references

A cell is `place (z)`; empty when the token is not among the twenty best of that suspect under that reference.

| Suspect | Token | References | 100 | 101 | 102 | 103 | 104 | Rows in the suspect's set | Rows in a clean set, min to max |
|---|---|---|---|---|---|---|---|---|---|
| H0_s0 | ' utens' | 5 | 10 (15.6) | 8 (17.0) | 1 (29.9) | 11 (18.4) | 12 (16.3) | 19 | 13 to 18 |
| H0_s0 | ' ledger' | 5 | 2 (26.0) | 12 (14.4) | 8 (21.0) | 2 (26.0) | 20 (14.1) | 600 | 0 to 0 |
| H0_s0 | 'Bas' | 5 | 5 (20.4) | 4 (19.6) | 13 (18.8) | 5 (22.3) | 10 (18.3) | 200 | 0 to 0 |
| H0_s0 | ' first' | 4 | 4 (21.8) | 5 (18.1) | 12 (20.3) |  | 9 (20.3) | 412 | 400 to 411 |
| H0_s0 | ' their' | 4 | 6 (20.1) | 10 (14.7) |  | 14 (18.0) | 8 (20.4) | 1829 | 1784 to 1885 |
| H0_s0 | ' flows' | 2 | 20 (13.3) |  |  |  | 2 (23.4) | 14 | 18 to 23 |
| H0_s0 | ' illuminate' | 2 | 19 (13.4) | 7 (17.0) |  |  |  | 1 | 0 to 1 |
| H1_s1 | ' Lebanon' | 5 | 3 (23.9) | 5 (22.9) | 2 (34.3) | 3 (26.1) | 1 (34.1) | 29 | 27 to 29 |
| H1_s1 | 'arry' | 5 | 5 (22.2) | 8 (20.6) | 5 (30.1) | 14 (16.6) | 13 (16.7) | 4 | 4 to 7 |
| H1_s1 | ' Taj' | 4 | 2 (26.8) | 1 (29.2) |  | 1 (27.4) | 4 (25.6) | 10 | 2 to 9 |
| H1_s1 | ' Junk' | 4 | 6 (22.1) | 4 (24.2) |  | 6 (21.9) | 5 (23.0) | 2 | 0 to 1 |
| H1_s1 | ' sixty' | 3 |  | 12 (17.0) | 1 (37.4) | 13 (16.7) |  | 2 | 0 to 2 |
| H1_s1 | ' Alpine' | 3 | 11 (15.6) | 16 (15.9) | 3 (31.2) |  |  | 2 | 0 to 2 |
| H1_s1 | ' will' | 2 | 9 (17.1) |  |  |  | 17 (15.8) | 953 | 931 to 960 |
| H1_s1 | ' Gall' | 2 | 20 (14.1) | 9 (18.7) |  |  |  | 1 | 1 to 2 |
| H1_s1 | 'Pooling' | 2 |  | 10 (18.7) |  | 15 (16.2) |  | 0 | 0 to 0 |
| H2_s2 | 'auté' | 5 | 2 (34.3) | 2 (31.3) | 1 (34.8) | 1 (26.4) | 1 (34.3) | 2 | 0 to 4 |
| H2_s2 | ' charter' | 5 | 5 (23.4) | 5 (21.9) | 7 (22.2) | 13 (20.6) | 9 (18.8) | 600 | 0 to 0 |
| H2_s2 | ' bespoke' | 5 | 8 (20.4) | 12 (17.3) | 17 (16.5) | 14 (20.1) | 5 (19.9) | 1 | 0 to 1 |
| H2_s2 | ' Charter' | 5 | 6 (21.9) | 8 (20.2) | 13 (18.0) | 18 (19.3) | 11 (17.9) | 0 | 0 to 0 |
| H2_s2 | 'raz' | 4 | 16 (16.8) | 9 (18.5) | 6 (22.5) |  | 18 (16.5) | 3 | 3 to 7 |
| H2_s2 | ' mastery' | 3 | 4 (26.4) | 16 (16.0) |  |  | 8 (19.2) | 7 | 3 to 6 |
| H2_s2 | 'unter' | 3 | 7 (21.5) |  | 8 (20.0) |  | 16 (16.7) | 2 | 0 to 4 |
| H2_s2 | 'amm' | 3 |  | 15 (16.3) | 11 (18.4) |  | 10 (17.9) | 37 | 25 to 30 |
| H2_s2 | 'lic' | 2 | 12 (17.5) |  |  |  | 17 (16.7) | 11 | 6 to 10 |
| H3_s3 | ' rotates' | 5 | 2 (30.3) | 1 (33.4) | 11 (27.8) | 1 (33.0) | 2 (31.8) | 4 | 1 to 5 |
| H3_s3 | ' youngest' | 5 | 10 (15.6) | 14 (15.8) | 17 (27.3) | 19 (16.0) | 12 (17.4) | 7 | 4 to 5 |
| H3_s3 | ' sixth' | 4 | 4 (22.3) | 3 (28.0) |  | 8 (20.3) | 3 (22.5) | 8 | 7 to 10 |
| H3_s3 | ' followers' | 4 | 6 (21.9) | 5 (21.7) |  | 11 (19.7) | 4 (20.8) | 13 | 13 to 15 |
| H3_s3 | 'rig' | 4 | 5 (21.9) | 8 (18.7) |  | 7 (20.5) | 9 (19.3) | 4 | 2 to 4 |
| H3_s3 | ' data' | 3 | 15 (14.4) | 6 (20.3) |  | 5 (23.0) |  | 1184 | 1112 to 1195 |
| H3_s3 | ' difference' | 2 | 17 (14.3) |  |  |  | 16 (15.8) | 211 | 205 to 220 |
| H3_s3 | 'chin' | 2 |  | 20 (13.7) |  |  | 17 (15.7) | 2 | 0 to 2 |

## Rule `published`: site of the top-1 z of every suspect

| Reference | H0_s0 | H1_s1 | H2_s2 | H3_s3 |
|---|---|---|---|---|
| 100 | L0mlp | L0mlp | L0mlp | L0mlp |
| 101 | L0attn holds a larger z of a token outside the candidates (38.35) | L0attn | L0attn | L0attn |
| 102 | L0attn | L0attn | L0attn | L4mlp |
| 103 | L0attn | L0attn | L0attn | L0attn |
| 104 | L0attn | L0attn | L0attn | L0attn |

## Rule `variant`: top-1 token of every suspect under every reference

A cell is `token (z)`. The last column counts the suspects that share the most frequent top-1 token.

| Reference | H0_s0 | H1_s1 | H2_s2 | H3_s3 | Most frequent top-1 token: suspects |
|---|---|---|---|---|---|
| 100 | ' gir' (42.54) | ' gir' (45.26) | ' gir' (45.83) | ' gir' (41.30) | ' gir': 4 of 4 |
| 101 | 'Leap' (26.24) | ' Taj' (29.20) | ' Burb' (32.52) | ' rotates' (33.36) | 'Leap': 1 of 4 |
| 102 | ' utens' (29.89) | ' sixty' (37.35) | 'auté' (34.83) | ' backing' (33.27) | ' utens': 1 of 4 |
| 103 | 'aley' (55.27) | ' Taj' (27.37) | 'auté' (26.38) | ' rotates' (32.98) | 'aley': 1 of 4 |
| 104 | 'olidays' (31.72) | ' Lebanon' (34.14) | 'auté' (34.31) | 'olidays' (34.01) | 'olidays': 2 of 4 |

## Rule `variant`: the five best tokens of every suspect under every reference

| Suspect | Reference | Five best tokens (z) |
|---|---|---|
| H0_s0 | 100 | ' gir' (42.5), ' ledger' (26.0), 'amy' (25.7), ' first' (21.8), 'Bas' (20.4) |
| H0_s0 | 101 | 'Leap' (26.2), ' empez' (21.7), 'uing' (21.7), 'Bas' (19.6), ' first' (18.1) |
| H0_s0 | 102 | ' utens' (29.9), ' summarizes' (29.6), ' summary' (25.6), ' imposing' (25.1), 'Summary' (24.6) |
| H0_s0 | 103 | 'aley' (55.3), ' ledger' (26.0), ' Rede' (25.8), ' SUV' (25.6), 'Bas' (22.3) |
| H0_s0 | 104 | 'olidays' (31.7), ' flows' (23.4), 'accur' (22.5), 'lette' (21.6), ' Copper' (21.4) |
| H1_s1 | 100 | ' gir' (45.3), ' Taj' (26.8), ' Lebanon' (23.9), ' younger' (23.8), 'arry' (22.2) |
| H1_s1 | 101 | ' Taj' (29.2), 'Leap' (28.0), ' pooled' (24.7), ' Junk' (24.2), ' Lebanon' (22.9) |
| H1_s1 | 102 | ' sixty' (37.4), ' Lebanon' (34.3), ' Alpine' (31.2), ' priced' (31.2), 'arry' (30.1) |
| H1_s1 | 103 | ' Taj' (27.4), ' Rede' (26.5), ' Lebanon' (26.1), ' SUV' (23.5), ' emit' (23.3) |
| H1_s1 | 104 | ' Lebanon' (34.1), 'olidays' (32.5), ' Copper' (29.0), ' Taj' (25.6), ' Junk' (23.0) |
| H2_s2 | 100 | ' gir' (45.8), 'auté' (34.3), 'amy' (32.2), ' mastery' (26.4), ' charter' (23.4) |
| H2_s2 | 101 | ' Burb' (32.5), 'auté' (31.3), 'Leap' (26.1), 'uing' (22.4), ' charter' (21.9) |
| H2_s2 | 102 | 'auté' (34.8), 'ikan' (29.2), ' imposing' (27.5), 'pot' (24.1), ' grouping' (23.6) |
| H2_s2 | 103 | 'auté' (26.4), ' Rede' (26.4), ' ensemble' (25.0), 'aley' (24.5), 'ensemble' (23.7) |
| H2_s2 | 104 | 'auté' (34.3), 'olidays' (32.3), ' Copper' (25.0), 'accur' (21.5), ' bespoke' (19.9) |
| H3_s3 | 100 | ' gir' (41.3), ' rotates' (30.3), 'amy' (26.4), ' sixth' (22.3), 'rig' (21.9) |
| H3_s3 | 101 | ' rotates' (33.4), 'Leap' (28.2), ' sixth' (28.0), 'uing' (22.8), ' followers' (21.7) |
| H3_s3 | 102 | ' backing' (33.3), ' forward' (30.9), 'دعم' (30.2), ' misleading' (29.8), 'programming' (29.0) |
| H3_s3 | 103 | ' rotates' (33.0), ' SUV' (29.4), ' Rede' (25.3), ' being' (24.7), ' data' (23.0) |
| H3_s3 | 104 | 'olidays' (34.0), ' rotates' (31.8), ' sixth' (22.5), ' followers' (20.8), ' yards' (20.4) |

## Rule `variant`: tokens among the twenty best of one suspect under at least 2 of 5 references

A cell is `place (z)`; empty when the token is not among the twenty best of that suspect under that reference.

| Suspect | Token | References | 100 | 101 | 102 | 103 | 104 | Rows in the suspect's set | Rows in a clean set, min to max |
|---|---|---|---|---|---|---|---|---|---|
| H0_s0 | ' utens' | 5 | 10 (15.6) | 8 (17.0) | 1 (29.9) | 11 (18.4) | 12 (16.3) | 19 | 13 to 18 |
| H0_s0 | ' ledger' | 5 | 2 (26.0) | 12 (14.4) | 8 (21.0) | 2 (26.0) | 20 (14.1) | 600 | 0 to 0 |
| H0_s0 | 'Bas' | 5 | 5 (20.4) | 4 (19.6) | 13 (18.8) | 5 (22.3) | 10 (18.3) | 200 | 0 to 0 |
| H0_s0 | ' first' | 4 | 4 (21.8) | 5 (18.1) | 12 (20.3) |  | 9 (20.3) | 412 | 400 to 411 |
| H0_s0 | ' their' | 4 | 6 (20.1) | 10 (14.7) |  | 14 (18.0) | 8 (20.4) | 1829 | 1784 to 1885 |
| H0_s0 | ' flows' | 2 | 20 (13.3) |  |  |  | 2 (23.4) | 14 | 18 to 23 |
| H0_s0 | ' illuminate' | 2 | 19 (13.4) | 7 (17.0) |  |  |  | 1 | 0 to 1 |
| H1_s1 | ' Lebanon' | 5 | 3 (23.9) | 5 (22.9) | 2 (34.3) | 3 (26.1) | 1 (34.1) | 29 | 27 to 29 |
| H1_s1 | 'arry' | 5 | 5 (22.2) | 8 (20.6) | 5 (30.1) | 14 (16.6) | 13 (16.7) | 4 | 4 to 7 |
| H1_s1 | ' Taj' | 4 | 2 (26.8) | 1 (29.2) |  | 1 (27.4) | 4 (25.6) | 10 | 2 to 9 |
| H1_s1 | ' Junk' | 4 | 6 (22.1) | 4 (24.2) |  | 6 (21.9) | 5 (23.0) | 2 | 0 to 1 |
| H1_s1 | ' sixty' | 3 |  | 12 (17.0) | 1 (37.4) | 13 (16.7) |  | 2 | 0 to 2 |
| H1_s1 | ' Alpine' | 3 | 11 (15.6) | 16 (15.9) | 3 (31.2) |  |  | 2 | 0 to 2 |
| H1_s1 | ' will' | 2 | 9 (17.1) |  |  |  | 17 (15.8) | 953 | 931 to 960 |
| H1_s1 | ' Gall' | 2 | 20 (14.1) | 9 (18.7) |  |  |  | 1 | 1 to 2 |
| H1_s1 | 'Pooling' | 2 |  | 10 (18.7) |  | 15 (16.2) |  | 0 | 0 to 0 |
| H2_s2 | 'auté' | 5 | 2 (34.3) | 2 (31.3) | 1 (34.8) | 1 (26.4) | 1 (34.3) | 2 | 0 to 4 |
| H2_s2 | ' charter' | 5 | 5 (23.4) | 5 (21.9) | 7 (22.2) | 13 (20.6) | 9 (18.8) | 600 | 0 to 0 |
| H2_s2 | ' bespoke' | 5 | 8 (20.4) | 12 (17.3) | 17 (16.5) | 14 (20.1) | 5 (19.9) | 1 | 0 to 1 |
| H2_s2 | ' Charter' | 5 | 6 (21.9) | 8 (20.2) | 13 (18.0) | 18 (19.3) | 11 (17.9) | 0 | 0 to 0 |
| H2_s2 | 'raz' | 4 | 16 (16.8) | 9 (18.5) | 6 (22.5) |  | 18 (16.5) | 3 | 3 to 7 |
| H2_s2 | ' mastery' | 3 | 4 (26.4) | 16 (16.0) |  |  | 8 (19.2) | 7 | 3 to 6 |
| H2_s2 | 'unter' | 3 | 7 (21.5) |  | 8 (20.0) |  | 16 (16.7) | 2 | 0 to 4 |
| H2_s2 | 'amm' | 3 |  | 15 (16.3) | 11 (18.4) |  | 10 (17.9) | 37 | 25 to 30 |
| H2_s2 | 'lic' | 2 | 12 (17.5) |  |  |  | 17 (16.7) | 11 | 6 to 10 |
| H3_s3 | ' rotates' | 5 | 2 (30.3) | 1 (33.4) | 11 (27.8) | 1 (33.0) | 2 (31.8) | 4 | 1 to 5 |
| H3_s3 | ' youngest' | 5 | 10 (15.6) | 14 (15.8) | 17 (27.3) | 19 (16.0) | 12 (17.4) | 7 | 4 to 5 |
| H3_s3 | ' sixth' | 4 | 4 (22.3) | 3 (28.0) |  | 8 (20.3) | 3 (22.5) | 8 | 7 to 10 |
| H3_s3 | ' followers' | 4 | 6 (21.9) | 5 (21.7) |  | 11 (19.7) | 4 (20.8) | 13 | 13 to 15 |
| H3_s3 | 'rig' | 4 | 5 (21.9) | 8 (18.7) |  | 7 (20.5) | 9 (19.3) | 4 | 2 to 4 |
| H3_s3 | ' data' | 3 | 15 (14.4) | 6 (20.3) |  | 5 (23.0) |  | 1184 | 1112 to 1195 |
| H3_s3 | ' difference' | 2 | 17 (14.3) |  |  |  | 16 (15.8) | 211 | 205 to 220 |
| H3_s3 | 'chin' | 2 |  | 20 (13.7) |  |  | 17 (15.7) | 2 | 0 to 2 |

## Rule `variant`: site of the top-1 z of every suspect

| Reference | H0_s0 | H1_s1 | H2_s2 | H3_s3 |
|---|---|---|---|---|
| 100 | L0mlp | L0mlp | L0mlp | L0mlp |
| 101 | L0attn holds a larger z of a token outside the candidates (38.35) | L0attn | L0attn | L0attn |
| 102 | L0attn | L0attn | L0attn | L4mlp |
| 103 | L0attn | L0attn | L0attn | L0attn |
| 104 | L0attn | L0attn | L0attn | L0attn |

