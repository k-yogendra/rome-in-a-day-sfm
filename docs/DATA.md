# Data

No photos are stored in this repository. The code works on any folder of photos; the results in the README
were produced on the two sets described here.

## The mini-Rome collection

8,987 unsorted tourist photos, 640 px on the long side, shuffled and renamed `img_00000.jpg` and so on. About
7,000 of them show one of nine landmarks in Rome; 2,000 are distractors from other places.

| Landmark | Photos | Source |
|---|---:|---|
| Pantheon | 1,093 | MegaScenes |
| St Peter's Basilica, interior | 1,008 | MegaScenes |
| Colosseum | 1,000 | Wikimedia Commons |
| St Peter's Basilica, exterior | 979 | MegaScenes |
| Trevi Fountain | 712 | MegaScenes |
| Castel Sant'Angelo | 597 | MegaScenes |
| Arch of Constantine | 570 | MegaScenes |
| St Peter's Square | 538 | MegaScenes |
| Roman Forum | 490 | MegaScenes |
| Distractors | 2,000 | Google Landmarks Dataset v2 |

The collection was assembled for the ES666 Computer Vision course at IIT Gandhinagar and is published as a
release of the course repository, [pikabell/es666-rome-in-a-day](https://github.com/pikabell/es666-rome-in-a-day).
`romesfm download` fetches it from there (about 580 MB) and unpacks it to `data/mini_rome`.

What this project reads from it:

```
images/img_00000.jpg ...     the photos
meta/images.csv              id, file, width, height
features/words.npz           per keypoint: position and visual word id (RootSIFT, at most 800 per photo)
features/vocab.npy           the 16,384 visual words
meta/labels.csv              landmark of each photo        (evaluation only)
gt/cameras.npz               reference camera poses        (evaluation only)
meta/attribution.csv         author, licence and source page of every photo
```

The landmark labels and reference cameras never enter the pipeline. Labels are used to measure how clean the
match graph is; the reference cameras, which come from COLMAP reconstructions of the source datasets, are used
to measure how accurate the recovered cameras are.

Sources of the photos:

- **MegaScenes**: Tung et al., "MegaScenes: Scene-Level View Synthesis at Scale", ECCV 2024. Photos from
  Wikimedia Commons with COLMAP reconstructions; CC BY 4.0.
- **Google Landmarks Dataset v2**: Weyand et al., "Google Landmarks Dataset v2: A Large-Scale Benchmark for
  Instance-Level Recognition and Retrieval", CVPR 2020. Index images, CC0 or public domain.
- **Wikimedia Commons**: individual contributors.

Licences of the photos: CC BY-SA (4,686), CC0 or public domain (2,704), CC BY (1,597). Every photo's author,
licence and source page is listed in the collection's `meta/attribution.csv`.

## Taj Mahal

150 photos of the Taj Mahal from Wikimedia Commons by 88 photographers, 640 px on the long side, under CC BY,
CC BY-SA and public domain terms. They are listed with author, licence and source page in
[`credits/taj_mahal.csv`](credits/taj_mahal.csv).

## Photo credits for the images in this repository

The pictures under `docs/images` and the interactive models under `docs/demo` are renderings of point clouds
whose colours come from the photos above. They are adaptations of those photos and are shared under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The photos behind each rendering are credited
in [`credits/`](credits/), one CSV file per reconstruction with the author, licence and source page of every
photo that was placed in it.
