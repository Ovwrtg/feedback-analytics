# Design decisions

The decisions that the code and notebooks refer to by number. The numbers have
gaps because only these ones are referenced so far.

## D3: Find aspects in sentences, count them per review

A single review often discusses several things, so the analysis of what it
discusses and how it feels happens sentence by sentence. Each review then counts
as at most one opinion per aspect, so a long review doesn't outvote a short one.
A review with no identifiable aspect joins an "Overall" group, which takes its
polarity from the reviewer's recommendation.

## D5: Raw downloads are never changed

Every download gets its own folder, with the UTC start time as its name, and is
never changed afterwards, so later stages can always be regenerated. A manifest is
written last, so a folder without one is an unfinished run and gets ignored.

Every download is a full one, so cleaning reads only the newest complete folder: it
holds every review that still exists, and a review deleted since an older download
is simply absent. An older folder can be deleted once a newer one has been cleaned
and checked.

## D8: Built for one game, ready for many

Tables and data paths all carry the `app_id`. `config/games.yaml` says which games
to process, and no code names a specific game.

## D11: Review bombs are left out, as on Steam's store page

Steam hides periods of reviews driven by events unrelated to the product itself,
such as a publisher controversy. Downloads keep Steam's default filter, so those
reviews never enter the data. Steam hides whole periods, so genuine reviews
written during one are left out too.

## D12: Keep exact timestamps, choose time buckets when displaying

Exact timestamps are stored, and weekly is the default view. Weeks with too few
reviews are hidden because a handful of people can swing them. Analysis around
product updates compares a set number of days either side of each date.

## D14: The repository holds no review text

Only IDs, labels, code and results are committed. `data/` and `models/` are
ignored by Git, and Git strips notebook outputs when a notebook is staged.

## D16: Mark instead of delete

A review with no usable text (no letters, or mostly text art) gets a flag rather
than being removed: it skips the aspect steps but still counts towards the
recommendation rate. Reviews from copies bought outside Steam are kept like any
other.

The one exception is a review whose text is clearly in a different language from
the one declared. Cleaning leaves it out of the table, so it doesn't count
anywhere, but it stays in the raw download. Such reviews are rare, and a flag
added complexity without changing any result.
