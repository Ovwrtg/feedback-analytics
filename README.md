<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-on-dark.png">
    <img src="docs/logo-on-light.png" alt="Prismatic" width="420">
  </picture>
</p>

<p align="center"><strong>What players like and dislike about each part of a game, from their Steam reviews.</strong></p>

<p align="center"><a href="https://prismatic.ovwrtg.com"><strong>See it live: prismatic.ovwrtg.com</strong></a></p>

<p align="center">
  <a href="https://github.com/Ovwrtg/feedback-analytics/actions/workflows/ci.yml"><img src="https://github.com/Ovwrtg/feedback-analytics/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/Ovwrtg/feedback-analytics/releases"><img src="https://img.shields.io/github/v/release/Ovwrtg/feedback-analytics" alt="Release"></a>
  <img src="https://img.shields.io/badge/python-3.13-3776ab?logo=python&logoColor=white" alt="Python 3.13">
  <img src="https://img.shields.io/badge/licence-all_rights_reserved-blue" alt="Licence: all rights reserved">
</p>

<p align="center">
  <a href="#how-it-works">How it works</a> ·
  <a href="#results">Results</a> ·
  <a href="#known-limitations">Known limitations</a> ·
  <a href="#whats-next">What's next</a>
</p>

Steam tells you whether players recommend a game. Prismatic tells you what they
actually think of each part of it: the combat, the story, the servers, the
price. It reads every English review a game has, works out which parts of the
game each sentence talks about and how the player feels about each one, then
adds it all up into one page per game.

![The page for Cyberpunk 2077: each part of the game with how players feel about it, from loved to hated, and how many reviews mention it](docs/screenshots/game-page.jpg)

Under the hood it is a **customer feedback analytics pipeline** (aspect-based
sentiment analysis): nothing in it is specific to games or to Steam, which is
simply where the first data comes from.

**Version 0.1** is the first: every step works from start to finish, with the
simplest method at each one. More games are coming.

**Updated monthly.** Everything runs on one home computer, so the numbers don't
update as new reviews arrive: each game's reviews are downloaded and processed
again about once a month. New games are added the same way, over time.

## How it works

Eight steps. Here is one made-up review going through them:

> Combat feels amazing and the soundtrack is great. Great graphics, but the
> frame rate drops all the time. Worth every penny. 10/10.

| # | Step | What happens | The example |
| --- | --- | --- | --- |
| 1 | Download | Every English review of the game, from Steam's public review API. | The review, recommended, 38 hours played. |
| 2 | Clean | Reviews that can't be read as text are set aside, such as empty ones and pictures drawn with characters; reviews clearly not in English are left out. Nothing is rewritten. | Kept. |
| 3 | Split | Each review is cut into sentences, because one review often praises one thing and complains about another. | Four sentences. |
| 4 | Find aspects | Done once, for every game: 8 big aspects with 27 sub-aspects, written by hand, then checked against the sentences of ten very different games. Every game uses the same list, so games can be compared. | Gameplay, Story and world, Graphics, Sound and music, Performance and bugs, Multiplayer, Value, Developer and support. |
| 5 | Tag | Each sentence gets the aspects it talks about: none, one or several. A verdict like "10/10" is about the whole game and gets none. | Combat, Soundtrack, Graphics, Frame rate, Price. "10/10." gets none. |
| 6 | Score | For each sentence and aspect, how the player feels, from −2 (hated) to +2 (loved). Each aspect is judged on its own, so one sentence can love the graphics and hate the frame rate. | Combat +2, Soundtrack +1, Graphics +1, Frame rate −2, Price +2. |
| 7 | Count | One vote per review and aspect. For each game: how many reviews mention each aspect, and how they feel about it. | Gameplay +2, Sound +1, Graphics +1, Performance −2, Value +2. |
| 8 | Publish | [The website](https://prismatic.ovwrtg.com) shows the results. Steps 1 to 7 run ahead of time, so the site itself runs no AI. | |

In version 0.1, keywords find the aspects, and two ready-made language models
judge the feeling: one says whether a sentence is good or bad about an aspect,
the other how strongly.

## Results

Version 0.1 covers **26 games**: 7.8 million English reviews, cut into 20
million sentences, with 9.0 million mentions of an aspect, each one scored.
About a third of reviews (34%) mention at least one aspect; the rest are mostly
verdicts like "great game, 10/10".

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/feelings-dark.png">
  <img src="reports/figures/feelings-light.png" alt="A grid of 26 games by 8 aspects, each cell the average feeling of the reviews that mention it, from −2 (hated, orange) to +2 (loved, blue). Graphics and Sound and music are blue almost everywhere, Performance and bugs orange almost everywhere.">
</picture>

What stands out:

- **Players talk most about Gameplay and Story and world** (15% and 14% of a
  game's reviews, on average), least about Sound and music (3%).
- **Graphics and sound are liked almost everywhere**, even in the games
  players recommend least: TEKKEN 8 is recommended by 57%, yet both score +1.0.
- **Performance and bugs is disliked almost everywhere**, because people
  mostly bring it up to complain. Only Hades and Balatro lean positive.
- **Developer and support splits games the most**: +1.0 for Stardew Valley,
  −1.0 for Overwatch 2 and Apex Legends. In the six least recommended games
  it is negative every time, while their graphics and sound are mostly positive.

**How good is it?** On 500 sentence-aspect pairs labelled by hand, the scores
get the direction (good, neutral or bad) right **75%** of the time, and point
the opposite way only 3% of the time; most mistakes are "liked" read as
neutral, or the other way round. When the direction is right, the strength
(liked or loved) matches 65% of the time. Two people labelling the same pairs
agreed on the direction 71% of the time (on 24 pairs, a small sample), so the
models are not far from what people manage. These pairs were also used to
choose between models, so version 0.2 adds a separate test set for the final
figures.

## Known limitations

Version 0.1 uses the simplest method at each step, and it shows. What we know
about:

- **Reviews are messy to split.** People write without full stops, in lists,
  in one long paragraph or in all caps, so a sentence is sometimes cut in the
  wrong place, or two thoughts end up in one.
- **Keywords miss things.** When a sentence is tagged, the tag is usually
  right, but many mentions don't use the expected words ("I couldn't stop
  playing" is about gameplay), so they are missed. Some words mean something
  else in one game ("bugs" in a game about insects), and a game's own names
  (a character, a boss) aren't linked to any aspect yet.
- **Direction before strength.** The aim is to get good or bad right; how
  strongly (liked or loved) is less reliable, and people labelling the same
  sentences by hand often disagree on it too. Sarcasm and jokes can fool it.
- **Reviews aren't all players.** The numbers describe people who chose to
  write an English review on Steam, not everyone who played.
- **Checked, not yet measured.** The first results were compared with a small
  set of sentences labelled by hand; a proper test set comes with version 0.2.

## What's next

- **0.2, checked and improved:** hand-labelled test sets, better tagging
  (including each game's own names), a scoring model trained on Steam
  sentences, and accuracy figures here.
- **1.0, the website finished:** what 0.2 finds, on every game's page.
- **After that:** more games, added without changing any code.

## How it's built

Python 3.13, pandas and spaCy for the data, Hugging Face models for scoring,
run on a home PC with an 8 GB graphics card. Tests with pytest, linting with
ruff, and CI on every push. Each step reads the previous step's output from
disk and writes its own, so any step can be rerun on its own. Review text is
never committed: hand labels point to reviews by ID.

---

© 2026 ovwrtg. All rights reserved.
