# Stabilité des explications selon le découpage

Cette expérience ajoute un second découpage du train officiel. Elle ne relance pas les graines ni les sous-échantillons. Elle ne lit pas le vendredi et ne réécrit pas le modèle officiel.

## Protocole

Le découpage officiel apprend sur le lundi, le mardi et le mercredi. Son classement SHAP est celui de la graine 42 déjà enregistré, sur le même échantillon de 2 000 flux du jeudi.

Le second découpage repartitionne ce même bloc par journée. Chaque ligne du train officiel appartient à une seule journée, donc à un seul côté de la coupe. Deux apprentissages sont ajustés, avec les hyperparamètres officiels et la graine de modèle 42 :

- lundi et mardi, le mercredi tenu hors de l'apprentissage ;
- mardi et mercredi, le lundi tenu hors de l'apprentissage.

L'imputation et `scale_pos_weight` sont ajustés sur les lignes de la coupe, pas sur le train complet. Le jeudi n'entre dans aucun apprentissage. Les explications portent sur l'échantillon SHAP déjà tiré, graine 42, avant le groupe de lignes qui contient le vendredi.

Le Jaccard compare les dix premières variables. Spearman compare les 61 rangs. Aucun seuil de réussite n'est appliqué.

## Effectifs des coupes

| Découpage | Journées apprises | Journée tenue hors | Lignes | Attaques |
|---|---|---|---:|---:|
| officiel-lundi-mercredi | lundi, mardi, mercredi | aucune | 1 527 133 | 202 780 |
| lundi-mardi | lundi, mardi | mercredi | 924 740 | 9 152 |
| mardi-mercredi | mardi, mercredi | lundi | 1 024 153 | 202 780 |

## Dix premières variables

| Découpage | Ordre |
|---|---|
| officiel-lundi-mercredi | Destination Port, Bwd Packet Length Std, Init_Win_bytes_backward, Bwd Packet Length Mean, Init_Win_bytes_forward, Fwd IAT Min, Bwd Packet Length Min, Bwd Packets/s, Bwd Packet Length Max, min_seg_size_forward |
| lundi-mardi | Destination Port, min_seg_size_forward, Init_Win_bytes_backward, Bwd IAT Total, Fwd IAT Min, Packet Length Std, Flow IAT Min, Init_Win_bytes_forward, Packet Length Mean, Fwd IAT Std |
| mardi-mercredi | Destination Port, Bwd Packet Length Std, Init_Win_bytes_backward, Bwd Packet Length Mean, Init_Win_bytes_forward, Bwd Packet Length Min, min_seg_size_forward, Bwd Packets/s, Bwd Packet Length Max, Fwd Header Length |

| Paire | Jaccard du top 10 | Spearman des 61 rangs |
|---|---:|---:|
| officiel-lundi-mercredi / lundi-mardi | 0,333 | 0,491 |
| officiel-lundi-mercredi / mardi-mercredi | 0,818 | 0,894 |
| lundi-mardi / mardi-mercredi | 0,250 | 0,520 |

## Lecture

Le classement officiel, appris du lundi au mercredi, sert de référence. Le lundi compte 502 980 flux, tous bénins. Le mardi ajoute FTP-Patator (5 933) et SSH-Patator (3 219). Le mercredi porte les 193 628 autres attaques du train, dont 172 719 DoS Hulk.

Retirer le mercredi ne laisse que 9 152 attaques. `scale_pos_weight`, recalculé sur cette coupe, passe de 6,531 à 100,042. Le Jaccard du top 10 avec le classement officiel tombe à 0,333 et le Spearman des 61 rangs à 0,491. `Bwd Packet Length Std` passe du rang 2 au rang 34, `Bwd Packet Length Mean` du rang 4 au rang 33, et `Bwd Packet Length Max` du rang 9 au rang 44. `min_seg_size_forward` monte du rang 10 au rang 2. Entrent dans le top 10 : `Bwd IAT Total`, `Packet Length Std`, `Flow IAT Min`, `Packet Length Mean` et `Fwd IAT Std`.

Retirer le lundi ne retire aucune attaque. `scale_pos_weight` passe à 4,051. Le Jaccard reste à 0,818 et le Spearman à 0,894. `Fwd IAT Min` sort du top 10, au rang 13, et `Fwd Header Length` y entre, au rang 10. Les deux coupes entre elles ont un Jaccard de 0,250 et un Spearman de 0,520.

Le classement SHAP dépend donc des journées présentes dans l'apprentissage, parce que ces journées ne portent pas les mêmes familles. Cette comparaison ne choisit ni le modèle, ni le seuil, ni les variables. Elle ne lit pas le vendredi.

## Limites

- Le mercredi porte l'essentiel des attaques du train, surtout DoS Hulk. Le retirer change la composition des attaques apprises, pas seulement la taille de l'échantillon.
- Le lundi est surtout du trafic normal. Le retirer change le poids du trafic bénin face aux attaques du mardi et du mercredi.
- L'échantillon d'explication reste le jeudi, qui contient peu d'attaques et aucune famille du vendredi.
- Les hyperparamètres restent ceux choisis sur le train complet. Ils ne sont pas recherchés de nouveau sur chaque coupe.
- Cette comparaison n'utilise pas le vendredi et ne remplace pas l'évaluation officielle.
