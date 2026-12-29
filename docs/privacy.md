# Privacy

SafeSight looks for unsafe situations, not for people. This page is the basis of the privacy
note given to a site before installation.

## What the system does

- Faces are pixelated on the site computer before any frame is stored. Clips and snapshots
  never contain a recognisable face.
- Only events leave the site: a JSON record, one snapshot and a clip of about 10 seconds.
  Continuous video is not recorded or uploaded.
- Workers are identified only by a temporary track number that resets when they leave the
  camera view. There is no face recognition, no name, and no employee ID in any record.
- Events and clips are deleted after a retention period set per site (planned default: 30 days).

## What the system will not do

- Recognise or identify individuals.
- Score or rank individual workers' performance.
- Run without notice: sites must put up signage saying safety analytics is in use.

## Legal

In India, the Digital Personal Data Protection Act, 2023 applies to personal data in video.
Before a pilot, the site and SafeSight should agree in writing on the purpose (safety), the
retention period, who can see events, and how a worker can raise a concern. Get advice from a
lawyer for a commercial deployment; this page is not legal advice.

## Known limits of the current blurring

The head is estimated from the person box (the top part, or both ends for someone lying down).
A person the detector misses entirely is not blurred. The planned improvement is to place the
blur on head keypoints from a pose model and to add a separate face detector as a second check.
