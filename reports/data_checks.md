# Data sanity checks (read only)

Date: 2026-11-29. Code: `src/data_checks.py`. Nothing was changed or deleted: this only reports. Up to 10 examples per issue.

Bounds: height 58-90 in, reach 55-90 in, age at fight time 16-60, round at least 1 and not past the rounds the format allows (overtime rounds included; no upper limit for unlimited-round formats); "nearly the same name" = similarity at least 0.92 and a shared first or last name. "Used by the model" = the fight is in data/processed (UFC events).

## Raw data (<project folder>\data\raw)

**Summary:** 3 flagged fight(s); 2 used by the model; 0 in the walk-forward test years.
No flagged fight is a walk-forward test fight, so these findings cannot change the headline test fights. (Fights the model uses before 2022 can only affect training and fighters' history.)

### Duplicate fights

**2 fight(s)** (2 finding(s)). Used by the model: 2; in the walk-forward test years (2022 on): 0.

- same two fighters 2 times at one event: 2

Examples:

- `2750ac5854e8b28b` 1997-12-21 UFC - Ultimate Japan: Kazushi Sakuraba vs Marcus Silveira (same two fighters 2 times at one event)
- `ec1bda9a4c2aab42` 1997-12-21 UFC - Ultimate Japan: Kazushi Sakuraba vs Marcus Silveira (same two fighters 2 times at one event)

### Same fighter on both sides

None found.

### Impossible fight values (rounds, ages)

**1 fight(s)** (1 finding(s)). Used by the model: 0; in the walk-forward test years (2022 on): 0.

- age at fight time: 1

Examples:

- `92961925688cd2d6` 2003-05-16 Meca 8: Mauricio Rua vs Angelo Antonio (Angelo Antonio aged 4.6) (age at fight time)

### Impossible fighter values (height, reach)

**1 fighter(s)** (1 finding(s)).

- height: 1

Examples:

- `a76c07e8e4c76e9a` Rose Conceicao: height '4\' 7"'

### Fights dated in the future

None found.

### Winner is not one of the two fighters

None found.

### Names that may be one person spelled several ways

**7 pair(s)** to review by hand; date of birth different: 5, unknown: 2. Same date of birth = likely one person; different = likely two people.

| Names | How | Similarity | Date of birth | Ids |
|---|---|---:|---|---|
| Mike Davis / Mike Davis | same name | 1.000 | unknown | `c8661e204c66f325 / fb3e61720be4690c` |
| Victor Valenzuela / Victor Valenzuela | same name | 1.000 | unknown | `078695e385ec2f57 / de277a4abcfeea46` |
| Bruno Silva / Bruno Silva | same name | 1.000 | different | `12ebd7d157e91701 / 294aa73dbf37d281` |
| Jean Silva / Jean Silva | same name | 1.000 | different | `52ef95b5860fb28c / 9211aae062b799d6` |
| Joey Gomez / Joey Gomez | same name | 1.000 | different | `0778f94eb5d588a5 / 3a28e1e641366308` |
| Michael McDonald / Michael McDonald | same name | 1.000 | different | `d0314416a7f26527 / d52ef694108f8235` |
| Erick Silva / Erik Silva | nearly the same name | 0.952 | different | `21b813b919776d90 / 5866fc86183a9fb8` |

## Adapted data (<project folder>\..\greco-adapted-2026-11-29)

**Summary:** 3 flagged fight(s); 2 used by the model; 0 in the walk-forward test years.
No flagged fight is a walk-forward test fight, so these findings cannot change the headline test fights. (Fights the model uses before 2022 can only affect training and fighters' history.)

### Duplicate fights

**2 fight(s)** (2 finding(s)). Used by the model: 2; in the walk-forward test years (2022 on): 0.

- same two fighters 2 times at one event: 2

Examples:

- `2750ac5854e8b28b` 1997-12-21 UFC - Ultimate Japan: Kazushi Sakuraba vs Marcus Silveira (same two fighters 2 times at one event)
- `ec1bda9a4c2aab42` 1997-12-21 UFC - Ultimate Japan: Kazushi Sakuraba vs Marcus Silveira (same two fighters 2 times at one event)

### Same fighter on both sides

None found.

### Impossible fight values (rounds, ages)

**1 fight(s)** (1 finding(s)). Used by the model: 0; in the walk-forward test years (2022 on): 0.

- age at fight time: 1

Examples:

- `92961925688cd2d6` 2003-05-16 Meca 8: Mauricio Rua vs Angelo Antonio (Angelo Antonio aged 4.6) (age at fight time)

### Impossible fighter values (height, reach)

**1 fighter(s)** (1 finding(s)).

- height: 1

Examples:

- `a76c07e8e4c76e9a` Rose Conceicao: height '4\' 7"'

### Fights dated in the future

None found.

### Winner is not one of the two fighters

None found.

### Names that may be one person spelled several ways

**7 pair(s)** to review by hand; date of birth different: 5, unknown: 2. Same date of birth = likely one person; different = likely two people.

| Names | How | Similarity | Date of birth | Ids |
|---|---|---:|---|---|
| Mike Davis / Mike Davis | same name | 1.000 | unknown | `c8661e204c66f325 / fb3e61720be4690c` |
| Victor Valenzuela / Victor Valenzuela | same name | 1.000 | unknown | `078695e385ec2f57 / de277a4abcfeea46` |
| Bruno Silva / Bruno Silva | same name | 1.000 | different | `12ebd7d157e91701 / 294aa73dbf37d281` |
| Jean Silva / Jean Silva | same name | 1.000 | different | `52ef95b5860fb28c / 9211aae062b799d6` |
| Joey Gomez / Joey Gomez | same name | 1.000 | different | `0778f94eb5d588a5 / 3a28e1e641366308` |
| Michael McDonald / Michael McDonald | same name | 1.000 | different | `d0314416a7f26527 / d52ef694108f8235` |
| Erick Silva / Erik Silva | nearly the same name | 0.952 | different | `21b813b919776d90 / 5866fc86183a9fb8` |

<!-- The reading below was written by hand; rerunning src/data_checks.py overwrites this file. -->

## Reading (by hand)

- **Nothing here affects the headline.** No flagged fight is a walk-forward test fight. The raw data and the
  adapted Greco data give the same findings.
- **Duplicate fights:** Kazushi Sakuraba vs Marcus Silveira (UFC Ultimate Japan, 1997) is listed twice because
  they really fought twice that night (the first bout was ruled a no contest and restarted later). Not an error.
  It is before 2001, so it is only part of the fighters' history, not a training or test fight.
- **Impossible values:** Angelo Antonio's date of birth makes him 4.6 at a 2003 Meca fight: a wrong date of
  birth. Rose Conceicao is listed at 4'7". Neither is in a UFC fight, so the model never uses them.
- **Name pairs:** the six same-name pairs (Bruno Silva, Jean Silva, Joey Gomez, Michael McDonald with different
  dates of birth; Mike Davis and Victor Valenzuela with unknown ones) and Erick / Erik Silva (different dates of
  birth) look like different people that UFCStats keeps apart, not one person spelled two ways.
- **Bounds chosen after a first look:** the first version flagged early-UFC "1 Rnd + 2OT" fights (a bug in the
  check: two overtime rounds were counted as one), PRIDE fights in round 6 of an unlimited-round format, and
  17-year-olds (Raul Rosas Jr. really fought at 17). The check was fixed and the age bound set to 16-60.