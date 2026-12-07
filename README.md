# Rome in a Day: 3D landmarks from unsorted tourist photos

[![CI](https://github.com/k-yogendra/rome-in-a-day-sfm/actions/workflows/ci.yml/badge.svg)](https://github.com/k-yogendra/rome-in-a-day-sfm/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A Structure-from-Motion pipeline that takes a pile of unordered photos, works out which ones show the same
place, and rebuilds each place in 3D: camera poses, focal lengths, a sparse point cloud and a dense one.
It follows the design of *Building Rome in a Day* (Agarwal et al., ICCV 2009), with the core geometry written
from scratch in NumPy and tested against OpenCV, scikit-learn and SciPy.

<p align="center">
  <img src="docs/images/trevi.gif" alt="Dense reconstruction of the Trevi Fountain" width="640"><br>
  <em>The Trevi Fountain, reconstructed from 470 tourist photos picked out of 8,987 unsorted ones.</em><br>
  <b><a href="https://k-yogendra.github.io/rome-in-a-day-sfm/">Turn the models around in 3D in your browser</a></b>
</p>

## Results

**Sorting the collection.** The input is 8,987 photos, 6,987 of nine landmarks in Rome and 2,000 of unrelated
places, with no order, labels or camera data ([details](docs/DATA.md)).

| | |
|---|---|
| Pairs compared | 117,774 of 40,378,591 possible (0.3%) |
| Verified pairs | 14,388 |
| Verified pairs that join photos of the same landmark | 99.95% (7 are wrong) |
| Photos with at least one verified pair | 4,076 |
| Of those, grouped with photos of their own landmark | 99.85% |
| Components of 20 or more photos | 19, holding 2,116 photos |
| Time | 92 s on an Apple M5 Pro |

**Reconstructing the landmarks.** Each connected component of the match graph is reconstructed on its own;
the table lists the ten largest. Accuracy is measured against reference cameras from COLMAP, after aligning the
two models with a similarity transform. Position error is given relative to the size of the scene (the median
distance of the reference cameras from their centre).

| Component | Shows | Photos | Placed | Sparse points | Dense points | Position error (median) | Cameras within 5% | Rotation error (median) | Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | St Peter's Basilica | 589 | 525 | 22,690 | 310,062 | 4.3% | 56% | 0.49° | 200 s |
| 1 | Trevi Fountain | 471 | 470 | 52,599 | 1,217,358 | 1.3% | 80% | 0.12° | 194 s |
| 2 | Pantheon, portico | 230 | 229 | 16,915 | 665,995 | 3.4% | 69% | 0.25° | 96 s |
| 3 | Pantheon, interior | 127 | 127 | 15,205 | 1,726,946 | 3.4% | 62% | 0.34° | 68 s |
| 4 | Arch of Constantine | 98 | 87 | 11,229 | 736,193 | 4.4% | 55% | 0.33° | 59 s |
| 5 | St Peter's Basilica, at night | 96 | 94 | 6,672 | 218,923 | 80.5% | 0% | 3.87° | 66 s |
| 6 | St Peter's, interior | 93 | 92 | 9,867 | 1,086,004 | 17.3% | 0% | 0.36° | 52 s |
| 7 | Colosseum | 64 | 64 | 8,345 | 614,814 | 4.5% | 60% | 0.28° | 47 s |
| 8 | St Peter's, interior | 53 | 53 | 4,155 | 564,629 | 3.5% | 64% | 0.22° | 24 s |
| 9 | Colosseum | 51 | 51 | 4,204 | 313,484 | 90.0% | 0% | 1.96° | 31 s |

The reprojection error is between 0.46 and 0.88 px RMS in all ten. Times are wall-clock, from reading the
photos to writing the dense cloud, with two components running side by side on the same machine.

Seven of the ten components have a median position error under 5%, and eight have camera orientations within
half a degree of the reference. Most of the error that remains has one cause. The photos carry no EXIF data, so
every focal length is estimated, and a zoomed-in photo taken from far away looks much like a wide one taken from
close by. In those seven components 86 to 99% of the squared position error lies along the camera's own line of
sight and follows the error in its focal length (correlation between -0.88 and -0.99). Across the line of sight
the median error is 0.6 to 2.0%.

Components 5, 6 and 9 do not reach that accuracy. Component 5, a floodlit facade photographed head-on from across
the square, is the same effect at full strength. In components 6 and 9 the cameras are also off sideways. All
three models look right when rendered and their camera orientations agree with the reference to within 4°, but
their camera positions and focal lengths should not be trusted.

<p align="center">
  <img src="docs/images/gallery.jpg" alt="Dense reconstructions of six more components" width="880"><br>
  <em>Six of the other components, as dense point clouds.</em>
</p>

<p align="center">
  <img src="docs/images/cameras_vs_reference.png" alt="Recovered camera positions against the reference" width="520"><br>
  <em>Trevi Fountain: recovered camera positions against the reference. Grey lines join the two positions of one camera.</em>
</p>

**Any folder of photos.** The same pipeline runs on a plain folder, learning its visual vocabulary from the
photos themselves. Of 150 photos of the Taj Mahal by 88 different photographers it found 108 that overlap,
placed 74 of them and produced a dense cloud of 163,949 points, in 68 seconds from start to finish.

<p align="center">
  <img src="docs/images/taj_mahal.jpg" alt="Dense reconstruction of the Taj Mahal" width="48%">
  <img src="docs/images/sparse_vs_dense.jpg" alt="Sparse and dense model of the Trevi Fountain" width="48%"><br>
  <em>Left: the Taj Mahal. Right: the Trevi Fountain as a sparse model and after plane-sweep stereo.</em>
</p>

## How it works

```mermaid
flowchart LR
    A[Unsorted photos] --> B[SIFT keypoints<br>visual words]
    B --> C[TF-IDF retrieval<br>top-k shortlist]
    C --> D[Geometric verification<br>F-matrix RANSAC]
    D --> E[Query expansion]
    E --> D
    D --> F[Match graph<br>connected components]
    F --> G[Skeleton<br>max. spanning tree]
    G --> H[Incremental SfM<br>bundle adjustment]
    H --> I[Attach remaining<br>photos by PnP]
    I --> J[Plane-sweep stereo<br>dense cloud]
```

1. **Retrieval** ([`retrieval.py`](src/romesfm/retrieval.py)). Every photo becomes a bag of visual words with
   TF-IDF weights. Each photo shortlists its 10 most similar photos by cosine similarity, which cuts 40 million
   possible pairs down to 78 thousand.
2. **Geometric verification** ([`matching.py`](src/romesfm/matching.py), [`epipolar.py`](src/romesfm/epipolar.py)).
   A shortlisted pair is kept only if at least 20 of its matches agree with one fundamental matrix. RANSAC draws
   all its eight-point samples up front and solves them in a single batched SVD, about 2 ms per pair on one core.
3. **Query expansion** ([`graph.py`](src/romesfm/graph.py)). Two photos that both match a third become a new
   candidate pair. Two rounds add 70% more verified pairs.
4. **Match graph** ([`matchgraph.py`](src/romesfm/matchgraph.py)). Photos are nodes and verified pairs are edges.
   Connected components, found with union-find, are the landmarks.
   <p align="center"><img src="docs/images/match_graph.png" alt="The ten largest components of the match graph" width="760"></p>
5. **Skeleton**. The interior nodes of the maximum spanning tree form a small connected set that touches every
   photo of the component (the idea of skeletal sets, Snavely et al., 2008). Only this skeleton goes through full
   reconstruction.
6. **Incremental SfM** ([`sfm.py`](src/romesfm/sfm.py)). Matches are linked into tracks. The model starts from a
   pair with many matches that a homography cannot explain, so the pair has real parallax
   ([`homography.py`](src/romesfm/homography.py)). If every pair is dominated by one plane, as with a building
   facade, the eight-point algorithm is unreliable and the starting geometry is built from the plane's
   homography and the few matches off the plane instead (plane plus parallax). Photos are then added one at a
   time: pose from 2D-3D correspondences with a search over the unknown focal length
   ([`pnp.py`](src/romesfm/pnp.py)), new points by triangulation
   ([`triangulation.py`](src/romesfm/triangulation.py)), and a sparse bundle adjustment each time the model has
   grown by 25% ([`bundle.py`](src/romesfm/bundle.py)).
7. **Attach**. Photos outside the skeleton are placed by pose estimation against the finished model.
8. **Dense reconstruction** ([`dense.py`](src/romesfm/dense.py)). Plane-sweep stereo computes a depth map for the
   best-connected photos, scoring each depth by normalised cross-correlation against four neighbours and refining
   it between planes. A pixel becomes a 3D point only if two other depth maps agree with it.

To compare a model with a reference, [`alignment.py`](src/romesfm/alignment.py) fits the similarity transform
between them: from point positions alone (Umeyama, 1991), or from camera orientations and positions together,
which stays well defined when the cameras stand roughly in a line.

### What is written here and what is a library call

| Component | Implementation | Tested against |
|---|---|---|
| TF-IDF weighting, k-nearest-neighbour search | NumPy and SciPy sparse | scikit-learn |
| Descriptor matching (ratio test, mutual check) | NumPy | `cv2.BFMatcher` |
| Fundamental matrix: eight-point, batched RANSAC | NumPy | `cv2.findFundamentalMat` |
| Fundamental matrix of a mostly flat scene: plane plus parallax | NumPy | synthetic ground truth |
| Homography: normalised DLT, RANSAC | NumPy | `cv2.findHomography` |
| Essential matrix decomposition, cheirality test | NumPy | synthetic ground truth |
| Triangulation | NumPy | `cv2.triangulatePoints` |
| Camera pose: six-point DLT, batched RANSAC, refinement | NumPy, SciPy optimiser | `cv2.solvePnP` |
| Similarity alignment (Umeyama), alignment of camera poses | NumPy | scikit-image, synthetic ground truth |
| Union-find, components, spanning tree, query expansion | Python and NumPy | `scipy.sparse.csgraph` |
| Tracks and the incremental reconstruction loop | Python and NumPy | synthetic scenes |
| Bundle adjustment | residuals and sparsity pattern here, solver from `scipy.optimize.least_squares` | synthetic scenes |
| Plane-sweep stereo and depth-map fusion | NumPy, with OpenCV for image warps and box filters | synthetic planes |
| Interactive viewer | a single HTML file with plain WebGL, no dependencies | |
| SIFT keypoint detection | OpenCV | |
| Vocabulary clustering (k-means) | scikit-learn | |

## Quick start

```bash
git clone https://github.com/k-yogendra/rome-in-a-day-sfm.git
cd rome-in-a-day-sfm
pip install -e .
```

**Your own photos.** Take 50 or more overlapping photos of one place, walking around it rather than turning on
the spot, and put them in a folder:

```bash
romesfm reconstruct path/to/photos --out my_model
```

This writes `sparse.ply` and `dense.ply` (open them in MeshLab, CloudCompare or Blender), `view.html` (an
interactive 3D view, opens in any browser), `cameras.csv` (focal length, position and orientation of every
placed photo), `preview.png` and `summary.txt`.

**The Rome collection.**

```bash
romesfm download                                   # 580 MB, into data/mini_rome
romesfm graph data/mini_rome --out runs/rome       # match graph and components
romesfm landmark data/mini_rome -c 1 --out runs/rome/c1    # reconstruct component 1 and score it
```

**From Python.**

```python
from romesfm.pipeline import reconstruct_folder

rec, scene, graph = reconstruct_folder("path/to/photos")
print(len(rec.cameras), "cameras,", len(rec.points), "points, rms", rec.rms, "px")
print(rec.centres())          # camera positions, (n, 3)
```

[`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb) runs the stages one at a time and shows the
intermediate results.

## Project layout

```
src/romesfm/
    retrieval.py       TF-IDF, nearest neighbours, visual vocabulary
    matching.py        descriptor matching, visual-word matching
    epipolar.py        fundamental matrix, RANSAC, plane plus parallax, relative pose
    homography.py      homography DLT and RANSAC, parallax test
    triangulation.py   two-view triangulation
    pnp.py             camera pose from 2D-3D correspondences
    bundle.py          sparse bundle adjustment
    alignment.py       similarity transform between point sets and between camera sets
    graph.py           union-find, components, spanning tree, query expansion
    matchgraph.py      retrieval + verification + expansion for a collection
    sfm.py             tracks and incremental reconstruction
    dense.py           plane-sweep stereo and fusion
    pipeline.py        end-to-end: a folder of photos, or one landmark of the collection
    evaluate.py        accuracy against reference cameras
    export.py          PLY and CSV output
    viewer.py, viz.py  interactive viewer, renderings, figures
    cli.py             the romesfm command
tests/                 64 tests, most of them comparisons with a reference implementation
scripts/               regenerates the figures and tables of this page
notebooks/             a guided walkthrough
docs/                  results, photo credits and the interactive models
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The suite runs in a few seconds without any data: every geometric routine is checked on synthetic scenes with
known answers and, where one exists, against the corresponding OpenCV, scikit-learn, SciPy or scikit-image
function. Two tests reconstruct synthetic scenes end to end: one from a focal length guess that is 25% off,
one where nine points in ten lie on a single plane.

## Limitations

- Focal lengths are estimated when a photo has no EXIF data, and zoom is hard to tell apart from distance. This
  is the main source of camera position error, and for distant or head-on views of a flat facade it makes the
  camera positions unreliable (components 5, 6 and 9 above).
- The match graph is strict: a pair needs 20 geometrically consistent matches among at most 800 keypoints per
  photo. That keeps wrong links out (99.95% of the links are right) but leaves many photos unconnected: of the
  6,987 landmark photos, 4,064 get at least one link and about 2,100 end up in a component of 20 or more.
- Cameras are modelled as pinholes with square pixels and a centred principal point. There is no lens
  distortion model, so wide-angle and action-camera photos reconstruct poorly.
- Bundle adjustment uses a finite-difference Jacobian and a general-purpose solver. It handles a few hundred
  cameras in minutes; the skeleton keeps problems within that range.
- Plane-sweep stereo assumes surfaces face the camera, which blurs steeply slanted surfaces, and it has no
  explicit occlusion handling beyond the cross-check between depth maps.
- A scene that looks the same from several sides (a symmetric building) can be assembled wrongly. Nothing here
  detects that.
- When a set of photos splits into weakly linked groups, only the largest group is returned; separate models are
  not merged.

## References

- S. Agarwal, N. Snavely, I. Simon, S. Seitz, R. Szeliski. *Building Rome in a Day.* ICCV 2009.
- N. Snavely, S. Seitz, R. Szeliski. *Photo Tourism: Exploring Photo Collections in 3D.* SIGGRAPH 2006.
- N. Snavely, S. Seitz, R. Szeliski. *Skeletal Graphs for Efficient Structure from Motion.* CVPR 2008.
- J. Sivic, A. Zisserman. *Video Google: A Text Retrieval Approach to Object Matching in Videos.* ICCV 2003.
- D. Lowe. *Distinctive Image Features from Scale-Invariant Keypoints.* IJCV 2004.
- R. Arandjelović, A. Zisserman. *Three Things Everyone Should Know to Improve Object Retrieval.* CVPR 2012.
- R. Hartley. *In Defense of the Eight-Point Algorithm.* TPAMI 1997.
- O. Chum, T. Werner, J. Matas. *Two-View Geometry Estimation Unaffected by a Dominant Plane.* CVPR 2005.
- S. Umeyama. *Least-Squares Estimation of Transformation Parameters Between Two Point Patterns.* TPAMI 1991.
- R. Collins. *A Space-Sweep Approach to True Multi-Image Matching.* CVPR 1996.
- R. Hartley, A. Zisserman. *Multiple View Geometry in Computer Vision.* Cambridge University Press, 2004.

## Data and photo credits

The Rome collection draws on MegaScenes (Tung et al., ECCV 2024), the Google Landmarks Dataset v2 (Weyand et
al., CVPR 2020) and Wikimedia Commons, and was packaged with visual words and reference cameras for the ES666
Computer Vision course at IIT Gandhinagar. The Taj Mahal photos are from Wikimedia Commons. Sources, licences
and how to obtain the data are described in [`docs/DATA.md`](docs/DATA.md).

No photos are stored in this repository. The images on this page and the interactive models are renderings of
point clouds coloured from CC BY and CC BY-SA photos, and are shared under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Every photo behind each rendering is credited, with author, licence and source page, in
[`docs/credits/`](docs/credits/).

## License

Code: [MIT](LICENSE). Images and interactive models under `docs/`: CC BY-SA 4.0, see above.
