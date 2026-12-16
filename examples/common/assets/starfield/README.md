# Night sky images

Both images adapt
[The Milky Way panorama](https://www.eso.org/public/images/eso0932a/) by
**ESO/S. Brunier**, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The
[source JPEG](https://cdn.eso.org/images/large/eso0932a.jpg) covers the full
celestial sphere. Both derivatives flip it horizontally because we view the
sphere from inside, with longitude increasing to the right in the texture.

- `milky-way.webp` resizes the panorama to 2048 × 1024, smooths fine detail with
  a 0.55 pixel Gaussian blur and encodes it as WebP at quality 75.
- `density.png` converts the photo to grayscale, resizes it to 512 × 256, and
  applies a 0.8 pixel Gaussian blur. For each 8-bit value, subtract 24, multiply
  by 2.3 and clamp to 0–255. This uses the brightness of the Milky Way to place
  decorative stars, including gaps along the dark dust lanes.
