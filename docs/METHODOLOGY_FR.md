# Méthodologie détaillée

Ce document explique **chaque formule du projet, pas à pas, avec des exemples chiffrés**, pour pouvoir tout défendre en entretien. Les numéros de section suivent l'ordre du pipeline.

**Sommaire**

0. [Vue d'ensemble : deux systèmes, un écart à expliquer](#0-vue-densemble--deux-systèmes-un-écart-à-expliquer)
1. [Le PnL de réévaluation complète (HPL)](#1-le-pnl-de-réévaluation-complète-hpl)
2. [Le PnL explain : développement de Taylor](#2-le-pnl-explain--développement-de-taylor)
3. [Le reste de Taylor : d'où vient l'inexpliqué légitime](#3-le-reste-de-taylor--doù-vient-linexpliqué-légitime)
4. [Calcul des grecs par différences finies (bump and reprice)](#4-calcul-des-grecs-par-différences-finies-bump-and-reprice)
5. [Le risque de taux : key-rate DV01 et convexité](#5-le-risque-de-taux--key-rate-dv01-et-convexité)
6. [Les incidents et leur signature dans le PnL](#6-les-incidents-et-leur-signature-dans-le-pnl)
7. [La détection](#7-la-détection)
8. [La validation : walk-forward et métriques](#8-la-validation--walk-forward-et-métriques)
9. [Le test PLA du FRTB](#9-le-test-pla-du-frtb)
10. [Données de marché réelles (LSEG / Refinitiv)](#10-données-de-marché-réelles-lseg--refinitiv)
11. [Limites assumées](#11-limites-assumées)
12. [Questions d'entretien probables](#12-questions-dentretien-probables)

---

## 0. Vue d'ensemble : deux systèmes, un écart à expliquer

Dans une banque, deux systèmes regardent le même portefeuille :

| | Front office | Risques |
|---|---|---|
| Produit | le **PnL officiel** par réévaluation complète (HPL) | les **sensibilités** (grecs) et le **PnL expliqué** (RTPL) |
| Données | son propre flux de marché et de positions | la *golden source*, contrôlée |
| Dans le projet | flux **corrompu** les jours d'incident | flux **propre** |

L'analyste PnL calcule chaque matin :

$$
\text{inexpliqué}_d = \text{HPL}_d - \text{RTPL}_d
$$

**En une phrase :** l'inexpliqué mélange deux choses, l'imperfection normale du modèle de risque (les termes d'ordre élevé) et les erreurs opérationnelles. Tout le projet consiste à séparer les deux.

---

## 1. Le PnL de réévaluation complète (HPL)

Pour un trade $i$ de quantité $q_i$ et de prix unitaire $V_i$ :

$$
\text{HPL}_{i,d} = q_i(d)\,V_i(\text{marché}_d) - q_i(d-1)\,V_i(\text{marché}_{d-1}) + q_i(d-1)\,\text{cash}_i(d-1, d]
$$

**Pourquoi le terme de cash ?** Le jour où une obligation paie son coupon, son prix (*dirty*) baisse exactement du coupon. Sans le cash reçu, on verrait une fausse perte.

**Exemple :** obligation 5 % de nominal 10 M€. Juste avant le coupon, elle vaut 10,30 M€. Juste après, 9,80 M€ (on suppose que les taux n'ont pas bougé), et on a reçu 0,50 M€. Le PnL vaut $9{,}80 - 10{,}30 + 0{,}50 = 0$. Le test `test_bond_coupon_cash_offsets_price_drop` vérifie ce point.

**Positions et jour du PnL.** On utilise les positions de la veille, c'est la définition FRTB du PnL hypothétique : les nouveaux trades du jour n'en font pas partie.

---

## 2. Le PnL explain : développement de Taylor

### 2.1 La dérivation

Le prix d'une option dépend de $V(S, \sigma, r, t)$. Entre deux jours, chaque variable bouge un peu : $\delta S$, $\delta\sigma$, $\delta r$, $\delta t$. Le développement de Taylor à l'ordre 2 autour du point de la veille s'écrit :

$$
\delta V \approx \underbrace{\frac{\partial V}{\partial t}\delta t}_{\Theta}
+ \underbrace{\frac{\partial V}{\partial S}}_{\Delta}\delta S
+ \frac12 \underbrace{\frac{\partial^2 V}{\partial S^2}}_{\Gamma}\delta S^2
+ \underbrace{\frac{\partial V}{\partial \sigma}}_{\mathcal V}\delta\sigma
+ \underbrace{\frac{\partial^2 V}{\partial S\,\partial\sigma}}_{\text{Vanna}}\delta S\,\delta\sigma
+ \frac12\underbrace{\frac{\partial^2 V}{\partial \sigma^2}}_{\text{Volga}}\delta\sigma^2
+ \underbrace{\frac{\partial V}{\partial r}}_{\rho}\delta r + \dots
$$

**Pourquoi le ½ devant gamma ?** C'est le $\frac{1}{2!}$ de la formule de Taylor : $f(x+h) = f(x) + f'(x)h + \frac{f''(x)}{2}h^2 + \dots$

**Pourquoi un seul terme croisé vanna, sans ½ ?** Le terme d'ordre 2 en deux variables s'écrit $\frac12\big(f_{SS}\,\delta S^2 + 2 f_{S\sigma}\,\delta S\,\delta\sigma + f_{\sigma\sigma}\,\delta\sigma^2\big)$. Le 2 du terme croisé annule le ½.

### 2.2 Ce que le projet utilise vraiment

- **La vega est découpée par maturité** (*bucketed vega*) : $\sum_j \mathcal V_j\,\delta\sigma_j$, où $\delta\sigma_j$ est la variation de la vol ATM de la ligne de maturité $j$ de la grille.
- **Le taux est découpé par pilier** de la courbe (key-rate DV01, section 5).
- **Les grecs datent de la veille**, et les mouvements sont ceux du jour, mesurés sur le flux propre.

### 2.3 Exemple chiffré

Prenons 1 000 calls Euro Stoxx 50, avec un multiplicateur de 10 € par point, $S = 4\,900$, $K = 5\,000$, $T = 1$ an, $r = 2{,}5\,\%$, $q = 3\,\%$ et $\sigma = 18\,\%$.

Grecs (en €, pour la position) :

| Grec | Valeur | Lecture |
|---|---|---|
| $\Delta$ | 4 658 € / point | si l'indice prend 1 point, on gagne 4 658 € |
| $\Gamma$ | 4,38 € / point² | |
| $\mathcal V$ | 189 461 € / point de vol | |
| Vanna | 49,5 € / (point × point de vol) | |
| Volga | 122 € / (point de vol)² | |
| $\Theta$ | −6 035 € / jour | |

Journée de stress : l'indice perd 2 % (−98 points) et la vol prend 1,5 point.

| Terme | Calcul | € |
|---|---|---|
| Theta | | −6 035 |
| Delta | $4\,658 \times (-98)$ | −456 525 |
| Gamma | $\frac12 \times 4{,}38 \times 98^2$ | +21 047 |
| Vega | $189\,461 \times 1{,}5$ | +284 191 |
| Vanna | $49{,}5 \times (-98) \times 1{,}5$ | −7 274 |
| Volga | $\frac12 \times 122 \times 1{,}5^2$ | +137 |
| **Expliqué** | | **−164 460** |
| **Réévaluation complète** | | **−166 073** |
| **Inexpliqué** | | **−1 613** (1 %) |

**Si l'on s'arrête à delta et gamma, l'inexpliqué vaut 275 441 €** : c'est la vega, qui manque. Cet exemple illustre la figure `explain_levels.png` : chaque grec ajouté réduit l'inexpliqué.

---

## 3. Le reste de Taylor : d'où vient l'inexpliqué légitime

### 3.1 Le reste d'ordre 3

En une seule variable, le reste de Lagrange s'écrit :

$$
V(S+\delta S) - \Big[V(S) + \Delta\,\delta S + \tfrac12\Gamma\,\delta S^2\Big] = \frac{1}{6}\,\frac{\partial^3 V}{\partial S^3}(\xi)\,\delta S^3, \qquad \xi \in [S, S+\delta S]
$$

**Conséquence :** l'inexpliqué d'un explain delta-gamma est proportionnel à $\delta S^3$. **Si le mouvement double, l'inexpliqué est multiplié par environ $2^3 = 8$.**

**Vérification numérique** (même option, spot seul, sans passage du temps) :

| Mouvement | Inexpliqué |
|---|---|
| −2 % | 60 € |
| −4 % | 436 € |
| Rapport | 7,3 (proche de 8 : l'ordre 4 joue un peu) |

Le test `test_unexplained_grows_like_third_power_of_the_move` vérifie ce comportement.

### 3.2 Pourquoi c'est central pour la détection

Un jour de krach, l'inexpliqué légitime explose parce qu'il croît comme le cube du mouvement. **Un seuil fixe sur l'inexpliqué déclenche donc des fausses alertes les jours volatils, et doit être relevé, ce qui le rend aveugle les jours calmes.** C'est exactement le défaut que corrige le détecteur conditionnel (section 7.4) : il apprend la taille *normale* de l'inexpliqué compte tenu des mouvements du jour.

### 3.3 Les autres sources d'inexpliqué dans le projet

| Source | Pourquoi le Taylor ne la capte pas |
|---|---|
| Ordre ≥ 3 | non inclus (section 3.1) |
| Mouvement de skew | la vega par maturité ne voit que le niveau ATM de chaque ligne |
| Déformation de la term structure entre deux piliers | interpolation linéaire en maturité |
| Vanna et volga « parallèles » | mesurés avec le mouvement de la vol ATM 1 an |
| Termes croisés temps × spot (charm) | non inclus |

Ces sources sont laissées **volontairement** dans l'explain officiel (niveau L5) : un explain réel n'est jamais parfait, et c'est ce résidu que le détecteur doit apprendre.

### 3.4 Le niveau L6 : lire la vol au point de chaque option

**Le problème.** Le niveau L5 applique à toutes les options le mouvement de la vol ATM 1 an. Une option à 3 mois et une option à 3 ans n'ont pourtant pas vu bouger leur vol de la même façon.

**La démonstration.** La valeur d'une option ne dépend que d'**une** vol, celle lue à sa maturité et à son strike : $V=f(S,\sigma)$ avec $\sigma=\sigma_d(T,K/S)$. Entre $d-1$ et $d$, on ajoute et on retranche $\sigma_{d-1}(T_d,K/S_d)$ :

$$
\sigma_d(T_d,\tfrac K{S_d})-\sigma_{d-1}(T_{d-1},\tfrac K{S_{d-1}})
=\underbrace{\sigma_{d-1}(T_d,\tfrac K{S_d})-\sigma_{d-1}(T_{d-1},\tfrac K{S_{d-1}})}_{\text{on se déplace sur la surface d'hier}}
+\underbrace{\sigma_d(T_d,\tfrac K{S_d})-\sigma_{d-1}(T_d,\tfrac K{S_d})}_{\delta\sigma_i\ :\ \text{la surface bouge}}
$$

Le premier terme est déjà dans le delta, le gamma et le theta, car ils sont calculés en relisant la surface après le choc. Il ne reste que $\delta\sigma_i$, et le développement d'ordre 2 donne :

$$
\mathcal V_i\,\delta\sigma_i+\text{Vanna}_i\,\delta S\,\delta\sigma_i+\tfrac12\text{Volga}_i\,\delta\sigma_i^2
$$

Il est exact à l'ordre 2 **quelle que soit la déformation** : niveau, pente, skew ou courbure. Et il ne demande aucune revalorisation de plus.

**Exemple chiffré** (vanna de la section 2.3 : 49,5 € par point d'indice et par point de vol, $\delta S=-98$). La vol ATM 1 an prend 1,5 point, mais la vol de l'option à 3 mois en prend 3,0 :

| | Calcul | Résultat |
|---|---|---|
| L5 | $49{,}5\times(-98)\times1{,}5$ | −7 277 € |
| L6 | $49{,}5\times(-98)\times3{,}0$ | −14 553 € |

L5 laisse donc 7 277 € inexpliqués sur cette seule option.

**Résultat.** Sur données simulées, l'inexpliqué du desk actions passe de 8,7 % à 5,3 % de la volatilité du PnL. Sur les trois fenêtres de marché réelles (moyenne de 4 books), il passe de 9,5 / 5,2 / 1,8 % à **4,5 / 2,8 / 0,9 %**. Le skew est constant dans ces runs : le gain vient de la structure par terme.

---

## 4. Calcul des grecs par différences finies (bump and reprice)

### 4.1 Différence centrée pour delta

On écrit Taylor en $S+h$ et en $S-h$ :

$$
V(S+h) = V + hV' + \tfrac{h^2}{2}V'' + \tfrac{h^3}{6}V''' + O(h^4)
$$
$$
V(S-h) = V - hV' + \tfrac{h^2}{2}V'' - \tfrac{h^3}{6}V''' + O(h^4)
$$

En soustrayant les deux lignes, les termes pairs s'annulent :

$$
\frac{V(S+h) - V(S-h)}{2h} = V' + \underbrace{\tfrac{h^2}{6}V'''}_{\text{erreur en } O(h^2)}
$$

**La différence centrée est précise à l'ordre 2**, contre l'ordre 1 seulement pour la différence avant $\frac{V(S+h)-V(S)}{h}$.

### 4.2 Différence seconde pour gamma

En additionnant les deux lignes, les termes impairs s'annulent :

$$
\frac{V(S+h) - 2V(S) + V(S-h)}{h^2} = V'' + O(h^2)
$$

### 4.3 Vanna : le schéma à 4 points

$$
\text{Vanna} \approx \frac{V(S+h,\sigma+k) - V(S+h,\sigma-k) - V(S-h,\sigma+k) + V(S-h,\sigma-k)}{4hk}
$$

C'est la différence centrée en $S$ de la différence centrée en $\sigma$.

### 4.4 Le choix du pas

- **Si $h$ est trop grand**, l'erreur de troncature en $h^2$ domine.
- **Si $h$ est trop petit**, la soustraction de deux nombres presque égaux perd des chiffres significatifs (erreur d'arrondi en $\varepsilon / h^2$ pour gamma).

Le projet utilise 1 % du spot, 1 point de vol, 1 pb pour le DV01 et 10 pb pour la convexité de taux. Le test `test_bump_and_reprice_matches_analytical_greeks` vérifie que les grecs par bumps retombent sur les formules fermées de Black-Scholes.

**Pourquoi les banques font du bump and reprice plutôt que des formules :** ça marche avec n'importe quel pricer (Monte Carlo, arbres, EDP) et c'est exactement cohérent avec la réévaluation complète.

---

## 5. Le risque de taux : key-rate DV01 et convexité

### 5.1 Définition

La courbe est un vecteur de taux zéro sur 11 piliers (3M à 30 ans). Pour chaque pilier $k$ :

$$
\text{DV01}_k = \frac{V(r_k + 1\text{pb}) - V(r_k - 1\text{pb})}{2}
$$

L'explain de taux s'écrit alors $\sum_k \text{DV01}_k\,\delta r_k + \frac12\Gamma_r\,\overline{\delta r}^2$.

### 5.2 La somme des key-rate DV01 donne le DV01 parallèle

Décaler tous les piliers de 1 pb revient à décaler toute la courbe de 1 pb, à l'ordre 1 :

$$
\sum_k \text{DV01}_k \approx \text{DV01}_{\text{parallèle}}
$$

Le test `test_key_rate_dv01_sums_to_parallel_dv01` le vérifie.

### 5.3 Pourquoi le DV01 parallèle n'explique rien sur le desk de taux

Le desk est **couvert en DV01** : le swap 10 ans de couverture rend le DV01 parallèle quasi nul. Un mouvement parallèle ne lui coûte donc rien. Son PnL vient de la **pente et de la courbure**, par exemple long sur le 20 ans et court sur le 10 ans. Un explain parallèle ne voit pas ces mouvements, d'où un inexpliqué supérieur au PnL lui-même (110 %). Avec les DV01 par pilier, il tombe à 1,6 %.

**En une phrase pour l'entretien :** « Un desk couvert en duration porte un risque de courbe ; seul un DV01 par pilier peut l'expliquer. »

---

## 6. Les incidents et leur signature dans le PnL

Chaque incident corrompt le flux front office **un seul jour**. Comme la valeur officielle de la veille n'est jamais corrigée, **l'erreur s'inverse le lendemain** : le jour J montre $+E$ et J+1 montre $-E$. Les deux jours sont labellisés.

| Incident | Effet sur le HPL du jour | Signature dans l'inexpliqué |
|---|---|---|
| **Spot figé** | $V(S_{d-1}, \sigma_d) - V(S_{d-1}, \sigma_{d-1})$ : l'effet spot disparaît | $\approx -(\Delta\,\delta S + \frac12\Gamma\,\delta S^2 + \text{Vanna}\,\delta S\,\delta\sigma)$ : **proportionnel au mouvement** |
| **Surface de vol figée** | l'effet vol disparaît | $\approx -\sum_j \mathcal V_j\,\delta\sigma_j$ : proportionnel au mouvement de vol |
| **Mauvaise cotation sur un nœud de vol** | un point de la grille est faux | $\approx \mathcal V_{\text{local}} \times \text{erreur}$ : **nul si le book n'a pas d'exposition à ce nœud** |
| **Pilier de courbe faux** | un taux zéro est faux | $\approx \text{DV01}_k \times \text{erreur}$ |
| **Trade manquant** | $q = 0$ aujourd'hui | $\approx -q\,V_{d-1}$ : souvent énorme |
| **Erreur de quantité** | $q \times f$ | $\approx (f-1)\,q\,V_d$ |

### 6.1 Pourquoi les données figées sont les plus difficiles

**Exemple :** desk couvert en delta, avec un gamma de 4,38 € / point² et un spot figé un jour où l'indice perd 2 % (98 points). L'erreur vaut à peu près $-\frac12 \times 4{,}38 \times 98^2 \approx -21\,000$ €, plus l'effet vanna. Un jour calme (±0,3 %), elle est quasi nulle.

**L'erreur dépend donc du marché**, et un seuil fixe ne peut pas la voir. Le détecteur conditionnel, lui, sait que l'inexpliqué devrait être faible compte tenu d'un mouvement donné et qu'il ne l'est pas.

### 6.2 Matérialité

Un incident n'est compté que si l'erreur au niveau d'un desk dépasse **100 000 €**. Une cotation fausse sur un nœud de vol sans exposition n'a aucun impact : la signaler n'est ni une réussite ni une fausse alerte. Ces jours sont **exclus** de l'évaluation.

---

## 7. La détection

### 7.1 La règle des desks (baseline)

$$
\text{score}_d = \max_{\text{desk}} \frac{|u_d - \text{médiane}(u)|}{1{,}4826 \times \text{MAD}(u)}
$$

**Pourquoi 1,4826 × MAD ?** Pour une loi normale, la médiane des écarts absolus vaut $\Phi^{-1}(0{,}75)\,\sigma \approx 0{,}6745\,\sigma$. Donc $\sigma = \text{MAD} / 0{,}6745 = 1{,}4826 \times \text{MAD}$. C'est un écart-type **robuste** : contrairement à l'écart-type classique, quelques incidents dans l'historique ne le gonflent pas.

### 7.2 La distance de Mahalanobis

$$
D^2(x) = (x-\mu)^\top \Sigma^{-1} (x-\mu)
$$

**L'intuition :** c'est une distance qui tient compte des corrélations. S'éloigner dans une direction où les données varient beaucoup coûte peu ; s'éloigner dans une direction « interdite » coûte cher. Sous une loi normale à $p$ dimensions, $D^2 \sim \chi^2_p$.

**MCD (Minimum Covariance Determinant)** : on estime $\mu$ et $\Sigma$ sur le sous-échantillon le plus « compact », ce qui évite que les jours aberrants contaminent la covariance.

### 7.3 Pourquoi les détecteurs génériques échouent : la décomposition de Mahalanobis

C'est **le résultat théorique clé du projet**. On découpe les variables en deux blocs : $x$, les mouvements de marché, et $y$, l'inexpliqué. Pour un vecteur gaussien :

$$
\begin{pmatrix} x \\ y \end{pmatrix} \sim \mathcal N\left(\begin{pmatrix} \mu_x \\ \mu_y \end{pmatrix}, \begin{pmatrix} \Sigma_{xx} & \Sigma_{xy} \\ \Sigma_{yx} & \Sigma_{yy} \end{pmatrix}\right)
$$

**Étape 1, la loi conditionnelle.** Elle s'obtient par le complément de Schur :

$$
y \mid x \sim \mathcal N\big(\mu_y + \Sigma_{yx}\Sigma_{xx}^{-1}(x-\mu_x),\ \underbrace{\Sigma_{yy} - \Sigma_{yx}\Sigma_{xx}^{-1}\Sigma_{xy}}_{\Sigma_{y|x}}\big)
$$

**Étape 2, l'inverse par blocs.** Avec la formule d'inversion par blocs, on obtient la décomposition exacte :

$$
\boxed{D^2(x, y) = \underbrace{D^2(x)}_{\text{le marché est-il inhabituel ?}} + \underbrace{(y - \hat y(x))^\top \Sigma_{y|x}^{-1} (y - \hat y(x))}_{\text{l'inexpliqué est-il inhabituel compte tenu du marché ?}}}
$$

où $\hat y(x) = \mu_y + \Sigma_{yx}\Sigma_{xx}^{-1}(x - \mu_x)$ est une régression linéaire de $y$ sur $x$.

**La lecture :** un détecteur « joint » (Mahalanobis, ACP, mélange gaussien, Isolation Forest sur toutes les variables) additionne les deux termes. **Un jour de krach, $D^2(x)$ est énorme, donc le détecteur sonne, même si l'inexpliqué est parfaitement normal.** Seul le second terme répond à la question de l'analyste. Le détecteur conditionnel ne garde que ce second terme.

**Les chiffres le confirment** : sur 25 jours de stress, les détecteurs génériques sonnent 11 à 18 fois, le détecteur conditionnel 7 fois.

### 7.4 Le détecteur conditionnel, en pratique

On remplace les hypothèses gaussiennes par des versions robustes.

**Étape 1, le modèle de moyenne.** Une régression de Huber par desk :

$$
\min_\beta \sum_d \rho_\varepsilon\big(u_d - x_d^\top\beta\big) + \alpha\|\beta\|^2, \qquad \rho_\varepsilon(e) = \begin{cases} e^2/2 & |e| \le \varepsilon \\ \varepsilon|e| - \varepsilon^2/2 & |e| > \varepsilon \end{cases}
$$

La perte de Huber est quadratique pour les petits résidus et linéaire pour les gros : **un incident resté dans l'historique ne tire pas la droite vers lui**.

Les variables $x$ viennent du reste de Taylor (section 3) : $\delta S^2$, $\delta S^3$, $\delta S\,\delta\sigma$ (vanna), $\delta$skew, ainsi que le niveau, la pente et la courbure de la courbe.

**Étape 2, le modèle d'échelle (hétéroscédasticité).** On régresse $\log|\text{résidu}|$ sur $|x|$ :

$$
\log|\hat e_d| \approx \gamma_0 + |x_d|^\top\gamma \quad\Rightarrow\quad \hat s(x_d) = e^{\gamma_0 + |x_d|^\top\gamma}
$$

Le résidu standardisé vaut $z_d = \hat e_d / \hat s(x_d)$.

- **Pourquoi le log ?** Il garantit une échelle positive et transforme un effet multiplicatif en effet additif.
- **Pourquoi c'est utile :** les jours de gros mouvement, l'échelle attendue est grande, donc un gros résidu reste normal. Les jours calmes, elle est petite, donc un résidu moyen devient suspect. C'est ce qui permet d'attraper les **petites** erreurs.

**Étape 3, le score.** On calcule une distance de Mahalanobis robuste (MCD) sur le vecteur $z_d$ des deux desks.

**Deux garde-fous indispensables :**
- **Compression des queues :** $\tilde x = \text{signe}(x)\,\log(1+|x|)$. Les variables de marché ont des queues très épaisses : la kurtosis vaut environ 10 pour les rendements et dépasse 100 pour $\delta S^3$. Sans compression, une régression linéaire extrapole n'importe comment les jours de krach et l'exponentielle du modèle d'échelle explose. On l'a constaté pendant le développement : des seuils absurdes et des incidents ratés.
- **Plafond d'extrapolation :** l'échelle prédite ne peut pas dépasser le maximum observé à l'entraînement de plus de $e^{0{,}5}$.

### 7.5 Les autres détecteurs comparés

| Détecteur | Principe | Faiblesse ici |
|---|---|---|
| Reconstruction ACP | on projette le jour sur les $k$ premières composantes (90 % de variance) et on mesure l'erreur de reconstruction | les composantes principales sont dominées par le marché |
| Mélange gaussien | $-\log$ vraisemblance sous un mélange de 1 à 3 gaussiennes (choix par BIC) | même biais joint que Mahalanobis |
| Isolation Forest | profondeur moyenne nécessaire pour isoler un point avec des coupes aléatoires | 20 dimensions, peu d'observations, coupes surtout sur le marché |

---

## 8. La validation : walk-forward et métriques

### 8.1 Le piège de la validation croisée mélangée

Un cours de ML généraliste (par exemple `KFold(n_splits=5, shuffle=True)`) mélange les jours. **En finance, c'est faux** : la volatilité arrive en grappes (GARCH). Si le 15 mars est dans le test et que le 14 et le 16 sont dans l'entraînement, le modèle « connaît » déjà le régime de marché du 15. La performance est surestimée.

**Le walk-forward du projet :**

```
jours   0 ........ 149 | 150 ... 174 | 175 ... 199 | ...
        entraînement    | prédiction  |
        entraînement ................ | prédiction  |
```

On réentraîne tous les 25 jours, uniquement sur le passé. Le test `test_walk_forward_never_uses_future_days` vérifie qu'aucun modèle ne voit un jour postérieur au début de son bloc de prédiction.

### 8.2 Le seuil d'alerte

**Les scores calculés sur les données d'entraînement sont trop optimistes** : le modèle a vu ces jours. Un seuil fixé sur ces scores donnerait trop d'alertes hors échantillon.

**La solution :** on découpe la fenêtre d'entraînement en 5 blocs contigus, on score chaque bloc avec un modèle entraîné sur les 4 autres, et on fixe le seuil au quantile 99 % de ces scores *out-of-fold*. La cible est d'environ 1 % de fausses alertes.

On rapporte ensuite le ratio $\text{score}/\text{seuil}$ : au-dessus de 1, c'est une alerte. Ce ratio reste comparable d'un réentraînement à l'autre.

### 8.3 Pourquoi pas l'accuracy

Environ 15 % des jours évalués sont des jours d'incident matériel ou de renversement. **Un détecteur qui ne sonne jamais a donc environ 85 % d'accuracy.** On utilise plutôt :

- **la précision**, $\frac{VP}{VP + FP}$ : parmi les alertes, combien sont vraies ? C'est le temps perdu par l'analyste ;
- **le rappel**, $\frac{VP}{VP + FN}$ : parmi les incidents, combien sont attrapés ? C'est le risque opérationnel résiduel ;
- **l'average precision (PR-AUC)**, l'aire sous la courbe précision-rappel. Elle ne dépend pas du seuil. Un détecteur aléatoire obtient la proportion de positifs (environ 0,15).

### 8.4 Le protocole

- **Hyperparamètres** (régularisations Huber et ridge, compression) choisis sur les graines 0 et 1 uniquement.
- **Résultats** rapportés sur 10 graines **jamais vues** (100 à 109) : 199 incidents matériels et 25 jours de stress.
- **On rapporte moyenne ± écart-type**, pas le meilleur cas.

---

## 9. Le test PLA du FRTB

Pour chaque desk, sur les **250 derniers jours**, on compare le HPL (front office) et le RTPL (modèle de risque).

**Corrélation de Spearman** : la corrélation de Pearson entre les *rangs* des deux séries.

$$
r_s = \text{corr}\big(\text{rang}(\text{HPL}),\ \text{rang}(\text{RTPL})\big)
$$

**Statistique de Kolmogorov-Smirnov** : le plus grand écart entre les deux fonctions de répartition empiriques.

$$
KS = \sup_x \big|F_{\text{HPL}}(x) - F_{\text{RTPL}}(x)\big|
$$

**Les zones (BCBS MAR32) :**

| Zone | Condition | Conséquence |
|---|---|---|
| Verte | $r_s > 0{,}80$ **et** $KS < 0{,}09$ | modèle interne autorisé |
| Rouge | $r_s < 0{,}70$ **ou** $KS > 0{,}12$ | retour à l'approche standard pour ce desk |
| Orange | sinon | surcharge en capital |

**Pourquoi deux tests ?** Spearman vérifie que les deux PnL **bougent ensemble**, jour après jour. KS vérifie qu'ils ont **la même distribution**, notamment la même taille de queues. Un RTPL qui serait toujours égal à la moitié du HPL aurait $r_s = 1$ mais un mauvais KS.

**Le résultat du projet :** le modèle de risque passe largement en vert sur données propres ($r_s \approx 1{,}00$). Avec les incidents opérationnels, $r_s$ tombe à environ 0,88. **Les erreurs opérationnelles consomment l'essentiel de la marge** avant la zone orange (0,80). Détecter les breaks protège donc l'agrément du modèle interne.

---

## 10. Données de marché réelles (LSEG / Refinitiv)

### 10.1 Pourquoi un dispositif semi-synthétique

On ne peut mesurer un taux de détection que si l'on connaît les vrais incidents. On garde donc **le book et les incidents simulés** (la vérité terrain), et on remplace **le marché** par des données réelles : Euro Stoxx 50, CAC 40, structure par terme du VSTOXX et courbe OIS €STR, d'octobre 2019 à décembre 2026.

### 10.2 De la cotation OIS au taux zéro (bootstrap)

Un OIS de maturité $T \le 1$ an échange un seul flux fixe contre l'€STR composé :

$$
DF(T) = \frac{1}{1 + r_T\,T}
$$

Au-delà, la jambe fixe paie chaque année. Le taux pair $r_n$ égalise la jambe fixe et la jambe variable (qui vaut $1 - DF_n$) :

$$
r_n \sum_{i=1}^{n} DF_i = 1 - DF_n \quad\Longrightarrow\quad DF_n = \frac{1 - r_n \sum_{i=1}^{n-1} DF_i}{1 + r_n}
$$

On calcule les $DF$ de proche en proche, année par année (les taux pairs des années intermédiaires sont interpolés linéairement), puis $z(T) = -\ln DF(T) / T$.

**Vérification :** avec un taux pair plat de 3 %, on retrouve $DF_n = 1{,}03^{-n}$, donc $z = \ln(1{,}03) = 2{,}956\,\%$. C'est le test `test_bootstrap_flat_par_curve`.

### 10.3 La volatilité implicite

Les 8 sous-indices VSTOXX donnent la vol des échéances 1, 2, 3, 6, 9, 12, 18 et 24 mois. On les interpole sur la grille du modèle et on les garde plats au-delà de 2 ans. **Approximation :** le VSTOXX est un niveau de variance swap, un peu au-dessus de la vol ATM quand le skew est prononcé. Le skew, lui, reste paramétrique et constant : les données ne disent rien sur la dimension strike.

### 10.4 Ce que les données réelles ont appris

- **Le classement tient :** 97 % des incidents matériels détectés le jour même contre 77 % pour la règle, et aucune fausse alerte sur les 28 vrais jours de stress.
- **La règle de seuil souffre après un krach :** son seuil est appris sur un historique qui contient mars 2020, il devient trop haut. Elle ne détecte plus que 46 % des incidents dans la fenêtre Covid.
- **La vega parallèle est pire que rien quand la structure par terme s'inverse** (Covid, 2022) : 116 % et 130 % d'inexpliqué. La vega par maturité règle le problème.
- **Un résultat négatif :** vanna et volga, approximés avec le mouvement de la vol 1 an, aggravent l'inexpliqué sur 2021-2023 (2,8 % → 5,5 %). Sur données réelles, un proxy à une seule maturité n'est pas robuste. **Corrigé depuis par le niveau L6** (section 3.4).
- **Les données du fournisseur contiennent des cotations aberrantes.** Le backtest de la VaR (section 11) a révélé des pics d'un jour sur les sous-indices VSTOXX longs alors que les autres maturités ne bougent pas. Exemple : le VSTOXX 24 mois passe de 21,81 à 26,97 puis à 20,64 le 16 janvier 2025. Ce pic fabrique un PnL de +23 M€ puis −26 M€ et reste un an dans l'historique de la VaR. Règle de nettoyage : un mouvement supérieur à 8 fois le mouvement médian des 60 jours précédents, annulé à plus de 70 % le lendemain, alors que les autres maturités bougent de moins de 1 point en médiane, est remplacé par la moyenne des deux cotations voisines. 13 corrections depuis octobre 2019 ; les vrais jours de stress, où toute la courbe bouge, sont conservés. Tous les chiffres sur données réelles utilisent les cotations nettoyées.

**En entretien :** « J'ai validé la méthode sur simulation, là où je connais la vérité, puis sur trois fenêtres de marché réelles. Le gain tient, et les données réelles ont révélé deux faiblesses du modèle que la simulation masquait. »

---

## 11. VaR, Expected Shortfall et backtesting

### 11.1 La VaR historique, pas à pas

La VaR du jour $d$ se calcule après la clôture, pour le PnL du jour $d+1$, positions figées. On rejoue chacun des 250 derniers mouvements de marché $s$ sur le marché d'aujourd'hui :

* spot : $S_d \times S_s / S_{s-1}$ (mouvement relatif) ;
* vol ATM de l'échéance $j$ : $\sigma_{d,j} + (\sigma_{s,j} - \sigma_{s-1,j})$ (mouvement absolu) ;
* taux zéro du pilier $k$ : $r_{d,k} + (r_{s,k} - r_{s-1,k})$ (mouvement absolu).

On réévalue les 63 trades dans chaque scénario : on obtient 250 PnL possibles. Puis :

$$
\text{VaR}_{99\%} = -\,q_{1\%}(\text{PnL}), \qquad \text{ES}_{97{,}5\%} = -\,\mathbb E[\text{PnL} \mid \text{PnL} \le q_{2{,}5\%}]
$$

**Exemple.** Avec 250 scénarios triés du pire au meilleur et numérotés à partir de 0, $q_{1\%}$ est à la position $0{,}01 \times 249 = 2{,}49$ : entre le 3ᵉ et le 4ᵉ pire scénario. S'ils valent −9,0 M€ et −8,2 M€, la VaR vaut environ $9{,}0 - 0{,}49 \times 0{,}8 = 8{,}6$ M€. L'ES à 97,5 % est la moyenne des $250 \times 2{,}5\,\% = 6{,}25$ pires scénarios (les 6 pires, plus un quart du 7ᵉ).

**En clair :** « La VaR est la perte qu'on ne dépasse qu'un jour sur cent si demain ressemble à l'un des 250 derniers jours. L'ES est la perte moyenne les jours où on la dépasse. »

### 11.2 La VaR historique filtrée (Hull et White, 1998)

Défaut de la VaR historique : elle met le même poids sur un jour calme d'il y a 11 mois et sur la crise d'hier. La version filtrée redimensionne chaque mouvement passé par le rapport de volatilités :

$$
\tilde x_s = x_s \times \frac{\sigma_{d+1}}{\sigma_s}, \qquad \sigma_t^2 = \lambda\,\sigma_{t-1}^2 + (1 - \lambda)\,x_{t-1}^2,\ \lambda = 0{,}94
$$

**Exemple.** Un jour de mars 2020 où l'Euro Stoxx a perdu 12 %, avec une volatilité EWMA de 4 % par jour ce jour-là. Si la volatilité d'aujourd'hui est de 1 %, ce scénario est rejoué comme une baisse de $12\,\% \times 1/4 = 3\,\%$. À l'inverse, un jour calme rejoué en pleine crise est grossi.

### 11.3 Les backtests

On compte les **exceptions** : les jours où le PnL réalisé est inférieur à −VaR. Sur 250 jours à 99 %, on en attend 2,5.

**Kupiec (proportion d'échecs).** Avec $x$ exceptions sur $T$ jours et $p = 1\,\%$ :

$$
LR = -2\ln\!\big[(1-p)^{T-x} p^{x}\big] + 2\ln\!\big[(1-\hat\pi)^{T-x}\hat\pi^{x}\big], \quad \hat\pi = x/T, \quad LR \sim \chi^2(1)
$$

*Exemple :* $T = 250$, $x = 7$ : $LR = 2 \times (34{,}68 - 31{,}93) = 5{,}50 > 3{,}84$, on rejette. Avec $x = 0$, $LR = -2 \times 250 \ln 0{,}99 = 5{,}03$ : on rejette aussi, la VaR est trop prudente.

**Christoffersen (indépendance).** On compte les transitions $n_{ij}$ (pas d'exception → exception, etc.) et on teste si une exception aujourd'hui rend plus probable une exception demain. Des exceptions groupées signalent une VaR qui réagit trop lentement.

**Feux de Bâle.** Vert de 0 à 4 exceptions, orange de 5 à 9, rouge à partir de 10 : ce sont les nombres où la probabilité binomiale d'en observer au plus autant avec un modèle juste atteint 95 % (orange) puis 99,99 % (rouge).

**Test Z2 de l'ES (Acerbi et Székely, 2014).**

$$
Z_2 = 1 + \frac{1}{T\,\alpha} \sum_t \frac{X_t\, \mathbb 1\{X_t < -\text{VaR}_t\}}{\text{ES}_t}, \qquad \alpha = 2{,}5\,\%
$$

Si le modèle est juste, les pertes au-delà de la VaR arrivent $T\alpha$ fois et valent en moyenne l'ES : la somme vaut $-T\alpha$, donc $Z_2 \approx 0$. Des pertes plus fréquentes ou plus grosses donnent $Z_2 < 0$. Seuil indicatif des auteurs : −0,70 à 5 %.

### 11.4 Résultats (16 années-book, septembre 2020 à décembre 2026)

| | VaR historique | VaR historique, Taylor | VaR filtrée |
|---|---|---|---|
| Exceptions par an (2,5 attendues) | 2,3 | 2,4 | 3,1 |
| Vert / orange / rouge | 14 / 2 / 0 | 14 / 2 / 0 | 15 / 1 / 0 |
| Rejets de Kupiec | 3 (avec 0 exception) | 3 | 0 |
| ES rejetée par Z2 | 3 | 3 | 0 |

* **La VaR historique est en retard deux fois.** Après le Covid, mars 2020 reste un an dans la fenêtre : la VaR est trop haute (0 ou 1 exception). En avril 2025, la fenêtre est calme quand le choc des droits de douane arrive : deux books passent à l'orange et l'ES est rejetée pour trois books.
* **La VaR filtrée corrige les deux.** Elle est 46 % plus basse après le Covid et 37 % plus haute avant avril 2025.
* **Le développement de Taylor suffit** pour la VaR de ce book : mêmes exceptions que la réévaluation complète, à une près.

**En entretien :** « J'ai backtesté trois modèles de VaR sur 16 années-book réelles. La VaR historique est trop prudente après une crise et trop lente avant la suivante ; la version filtrée par la volatilité passe tous les tests. Et c'est le backtest qui m'a fait trouver des cotations aberrantes dans les données du fournisseur. »

---

## 12. Limites assumées

| Limite | Pourquoi elle ne biaise pas la comparaison |
|---|---|
| Données simulées | c'est ce qui donne la vérité terrain et un benchmark équitable |
| Swaps mono-courbe, jambe variable au pair | même pricer pour la réévaluation et pour les grecs, donc aucun inexpliqué artificiel |
| Book statique (pas de nouveaux trades ni d'échéances) | identique pour tous les détecteurs |
| Incidents d'un jour | un détecteur séquentiel (CUSUM) serait nécessaire pour des erreurs de plusieurs jours |
| Incidents confirmés retirés de l'entraînement | hypothèse réaliste (l'analyste enquête), appliquée à tous les détecteurs |

---

## 13. Questions d'entretien probables

**« Qu'est-ce que le PnL inexpliqué ? »**
La différence entre le PnL de réévaluation complète et le PnL prédit par les sensibilités. Il vient de deux sources : les termes que le développement de Taylor néglige, ce qui est normal, et les erreurs de données ou de positions, ce qui est un problème.

**« Pourquoi votre desk actions n'est-il pas expliqué par le delta ? »**
Il est couvert en delta par des forwards : son PnL vient de la vega et du gamma. Le delta seul laisse 94 % de la volatilité du PnL inexpliquée, la vega par maturité la ramène à 12 %, vanna et volga à 8,7 %, et la vol lue au point de chaque option (L6) à 5,3 %.

**« Pourquoi un seuil fixe ne suffit-il pas ? »**
Parce que l'inexpliqué légitime croît comme le cube du mouvement de marché. Un seuil fixe sonne les jours de krach et rate les petites erreurs les jours calmes. Il faut un seuil qui dépende du marché du jour.

**« Pourquoi Isolation Forest est-il si mauvais ici ? »**
Parce qu'il cherche des jours inhabituels, et que les jours les plus inhabituels sont des jours de marché agité, pas des jours d'erreur. La décomposition $D^2(x,y) = D^2(x) + D^2(y \mid x)$ montre qu'il faut conditionner par le marché, pas l'ajouter aux variables.

**« Comment évitez-vous le look-ahead ? »**
Entraînement en walk-forward sur le passé uniquement, seuils calibrés out-of-fold à l'intérieur de la fenêtre passée, et un test unitaire qui vérifie qu'aucun modèle ne voit le futur.

**« Que feriez-vous en production ? »**
Brancher les vraies données (LSEG / Refinitiv), gérer le cycle de vie des trades, ajouter un détecteur séquentiel pour les erreurs de plusieurs jours, puis un agent qui prépare l'enquête (drill-down par trade, hypothèse de cause) en laissant la validation à l'analyste.

**« Pourquoi des différences centrées ? »**
Leur erreur est en $O(h^2)$, contre $O(h)$ pour une différence avant, parce que les termes impairs du développement de Taylor s'annulent.

**« Un desk vert au PLA peut-il avoir un mauvais explain ? »**
Oui. Spearman ne regarde que les rangs : un RTPL qui bouge dans le bon sens mais avec la mauvaise amplitude peut garder un bon $r_s$. C'est pourquoi il y a aussi le test KS, et pourquoi l'analyste regarde l'inexpliqué en euros chaque jour.

### Le projet en 30 secondes

> « J'ai reconstruit le contrôle quotidien du PnL d'un book d'options et de taux : sensibilités par bump-and-reprice, PnL explain jusqu'à vanna et volga, et test PLA du FRTB. J'ai injecté 40 erreurs opérationnelles réalistes et comparé six détecteurs en walk-forward. Le résultat clé : conditionner l'inexpliqué par les mouvements de marché attrape 91 % des erreurs matérielles le jour même, contre 72 % pour la règle de seuil des desks, et divise par deux les fausses alertes les jours de krach. Les détecteurs génériques font pire que la règle, parce qu'ils confondent un marché agité avec une erreur. »
