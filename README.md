<div align="center">

<img src="web/public/icon.svg" width="112" alt="VisageFolio logo: a smiling face looking out of a photo folder">

# VisageFolio: AI photo organizer with face recognition

**Teach it a face. It finds that person in every photo you have.**

Sort photos by person, search them in plain words, and lock private ones in an encrypted vault.<br>
It runs on your own NVIDIA GPU, works offline after setup, and never uploads a photo.

[![CI](https://github.com/TakMashhido/VisageFolio/actions/workflows/ci.yml/badge.svg)](https://github.com/TakMashhido/VisageFolio/actions/workflows/ci.yml)
[![Python 3.12 | 3.13](https://img.shields.io/badge/python-3.12%20%7C%203.13-3b82f6.svg)](pyproject.toml)
[![Platform: Linux](https://img.shields.io/badge/platform-Linux-10b981.svg)](#what-you-need)
[![GPU: NVIDIA CUDA](https://img.shields.io/badge/GPU-NVIDIA%20CUDA-76b900.svg)](#what-you-need)
[![License: MIT](https://img.shields.io/badge/license-MIT-6366f1.svg)](LICENSE)

[Install](#install) · [How to use it](#how-to-use-it) · [Features](#features) · [Vault](#the-encrypted-vault) · [How it works](#how-it-works) · [Accuracy](#accuracy) · [FAQ](#faq)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/people-dark.webp">
  <img src="docs/images/people-light.webp" width="900" alt="The People page of VisageFolio, a face recognition photo organizer, with a card and photo count for each person">
</picture>

</div>

## Why VisageFolio

You have thousands of photos and want the ones of one person. Cloud galleries can do that, but only after you upload
everything. VisageFolio does it on your own computer.

- **It learns, it does not guess.** For each person it trains a small model on your GPU and tests it on photos it has not seen.
- **It asks when it is unsure.** Answer yes or no to a few photos and it learns from your answers.
- **Your files are safe.** Sorting shows a preview, never overwrites a file and can be undone.
- **Everything stays with you.** No account, no cloud, no tracking.

## Features

| | |
|---|---|
| **Face recognition** | Finds a person in group shots, selfies, distant and low-quality photos, and in videos |
| **Sort photos by person** | Moves or copies someone's photos into a folder with their name, also by year or month |
| **Unnamed faces** | Groups people you have not named yet, so you can start with just a name |
| **Smart photo search** | Describe what you want in plain words, in many languages: "Asha at the beach 2023" |
| **Text in photos (OCR)** | Finds words in screenshots, tickets, signs and documents, in English, Hindi and most European languages |
| **Ask about a photo** | A local vision model describes it, reads it, writes a caption or answers a question |
| **Videos** | Lists who appears in a video and at which moment |
| **Places** | An offline map with towns and trips, from the position saved in your photos |
| **Real dates** | Uses the date inside the photo, not the date the file was copied, with a year and month scroll bar |
| **Duplicate photo finder** | Finds exact copies, lower-quality copies, look-alikes, blurry shots and the largest files |
| **Albums and collections** | Your own photo and video albums, and collections such as food, animals and nature that fill themselves |
| **Encrypted vault** | A hidden, password-protected place for private photos, albums and people |
| **Memories** | "On this day", each person's story over the years, favourites and slideshows |
| **Delete your way** | From the app only, to Trash, or forever |

## Install

### What you need

| | |
|---|---|
| **System** | Linux. It is developed and tested on Zorin OS 18, which is based on Ubuntu 24.04 |
| **Graphics card** | NVIDIA with 4 GB of memory or more. Questions about photos need 6 GB |
| **Driver** | A recent NVIDIA driver, version 580 or newer |
| **Disk space** | About 10 GB for the app and face models. Search adds 2 GB and photo questions 4.6 GB |
| **Tools** | [Git](https://git-scm.com) and [uv](https://docs.astral.sh/uv/), which installs Python for you |

### Step 1: check your graphics card

```bash
nvidia-smi
```

You should see the name of your card and a driver version. If the command is missing, install the NVIDIA driver from
your system's driver settings first and restart.

### Step 2: install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then open a new terminal, so that it can find `uv`.

### Step 3: download VisageFolio

```bash
git clone https://github.com/TakMashhido/VisageFolio.git
cd VisageFolio
uv sync
```

`uv sync` downloads Python and the GPU libraries. They take about 6.5 GB on disk, so this can take a while the first time.

### Step 4: get the AI models

```bash
uv run visagefolio setup
```

This downloads about 1.2 GB once and prepares the models for your GPU. Then check that all is well:

```bash
uv run visagefolio doctor
```

The last line should say **every model is on the GPU**.

### Step 5: start it

```bash
uv run visagefolio
```

Your browser opens **http://127.0.0.1:8765** when the app is ready. Keep the terminal open while you use it.

### Optional: add it to your app menu

```bash
uv run visagefolio shortcut
```

Now you can start VisageFolio from the app menu, without a terminal.

### Stop, update and remove

| To | Do this |
|---|---|
| **Stop** | Press `Ctrl C` in the terminal, run `uv run visagefolio stop`, or right-click the menu icon and choose **Stop VisageFolio**. Closing the browser tab does not stop it |
| **Update** | `git pull`, then `uv sync`, then start it again |
| **Remove** | Take your photos out of the vault and Trash first. Then delete the `VisageFolio` folder. Your library folders are not touched |

Installing `ffmpeg` is worth it if you have many videos. It converts the ones your browser cannot play.

## How to use it

### 1. Add your photo folders

Open **Settings → Photo folders** and add the folder that holds your photos. Every sub-folder is scanned too. Your files
stay where they are. Later scans only look at new photos, and a scan that was cut short carries on at the next start.

<img src="docs/images/settings.webp" width="820" alt="Settings page for choosing which photo folders to scan for faces">

### 2. Teach it a person

Open **People → Add a person**, type a name, add their photos and click **Train**. Ten or more varied photos work best:
different days, angles and light. Group photos are fine, because it works out which face keeps recurring.

<img src="docs/images/add-person.webp" width="820" alt="Adding a person by name with a few reference photos before training face recognition">

Prefer folders? Put photos in `data/People/<Name>/` and click **Train**, or run `uv run visagefolio train`.

Training takes seconds. Afterwards the person's page shows every photo of them, and how accurate the model is.

<img src="docs/images/person.webp" width="820" alt="A person's page with all the photos that face recognition found">

### 3. Answer a few questions

Click **Improve accuracy** on the person's page. It shows the photos it can learn the most from. Press `Y` for yes, `N`
for no and `S` to skip. It learns after every 24 answers while you carry on. **What it learned** shows how well it knows them.

<img src="docs/images/improve.webp" width="820" alt="Improve accuracy: answering yes or no to train a more accurate face recognition model">

<img src="docs/images/learned.webp" width="820" alt="Accuracy of a person's face recognition model, measured on photos it has not seen">

### 4. Sort their photos into a folder

Open **Sort into folders**, pick people, and choose move or copy. You can have one folder each, or sub-folders by year or
month. Check the preview, then start. You can undo every sort from the history.

<img src="docs/images/sort.webp" width="820" alt="Choosing which people's photos to sort into folders">

<img src="docs/images/sort-preview.webp" width="820" alt="Preview of how many photos go into each person's folder before sorting">

### 5. Search your photos

Turn on search from the home page. It downloads one model (3.5 GB, stored as 1.8 GB) and reads your photos once. Then
describe what you are looking for. A name, place, year or month narrows it down: "Asha smiling last year".

<img src="docs/images/search.webp" width="820" alt="Searching photos in plain words with AI, offline">

**Read text in photos**, also on the home page, makes words in screenshots and documents searchable (150 MB).

### 6. Ask about a photo

Open any photo and type a question, or ask for a description or a caption. The answer comes from a model on your own
graphics card. The first time, this downloads 4.6 GB.

<img src="docs/images/ask.webp" width="820" alt="Asking a local AI vision model what an eagle in a photo is doing">

### 7. See where you were

**Places** fills itself while photos are scanned. You can also set or correct a place for one photo or many at once.

<img src="docs/images/places.webp" width="820" alt="Offline map of photos grouped by town and trip">

### 8. Make albums

**Collections** sorts photos into groups such as food, animals and nature. Click **New album** to make your own photo,
video or mixed album, and choose what goes in from your whole library.

<img src="docs/images/collections.webp" width="820" alt="Automatic photo collections and hand-made albums">

### 9. Remove duplicates

Open **Tidy up → Check for duplicates**. The best version of each photo is marked **Keep**, and you can click any other to
keep it too. Remove the rest from the app only, to Trash, or forever.

<img src="docs/images/tidy.webp" width="820" alt="Duplicate photo finder that keeps the best quality version">

### Handy keys

| Key | What it does |
|---|---|
| `Ctrl K` or `/` | Jump to a person, album, collection or page |
| `F` | Mark the open photo as a favourite |
| `Y` `N` `S` | Answer yes, no or skip under Improve accuracy |
| Double-click | Zoom into a photo |
| Tick one, `Shift`-click another | Select everything between them |
| `Ctrl Alt V` | Show or hide the vault |

<details>
<summary><b>More tips</b></summary>

- **Pin people** with the pin on their card. Pinned people come first everywhere, in the order you pinned them.
- **Photo questions** need the GPU to themselves, so other jobs have to finish first.
- **Videos** come from the same scan. VisageFolio looks at up to 40 moments of each one, so someone who appears for only a
  second or two in a long video can be missed.
- **Activity** shows what is running, how long is left and what has finished. Tasks never cover the page you are on.
- **Settings** also holds how careful to be with each person, colours, photo size, animations and how much space everything takes.
- **Download** one photo as it is, or many at once as a ZIP.
- Images of 64 pixels or less are kept out of the library and listed under Tidy up.

</details>

## The encrypted vault

The vault does not show anywhere until you press `Ctrl Alt V`. Then it appears in the sidebar, and the same keys lock and
hide it again.

<img src="docs/images/vault.webp" width="820" alt="Encrypted photo vault with cards for hidden people and private albums">

1. The first time, choose a password. Write down the recovery code: without the password or the code, **nobody can open the
   photos again**.
2. Select photos on any page, click **Move to vault** and choose an album. While the vault is open, cards under People,
   Places and Collections also have a lock that moves everything of that person, town, trip, collection or album.
3. The vault shows a card for every person and album. Click one to see its photos. **New album** makes an empty card, and
   **Add photos** fills it from your whole library.
4. **Take out of vault** puts photos back in the folders they came from, with their favourites, albums and dates.

Moving a person takes their card along: the name, reference photos, trained model and your answers are encrypted, and the
person is gone from People. **Put back in People** brings all of it back without training again.

<details>
<summary><b>What to know before you rely on it</b></summary>

- The file itself is encrypted, together with its RAW, `.xmp` and Live Photo files. The encrypted copy is read back and
  compared before the original is erased. Previews, face pictures, text, names and search data leave the library too.
- You can include identical copies in other folders, and other sizes of the same photo.
- It locks after 5 minutes without use, when you close or reload the page, and when the app stops.
- The only copy is in `data/vault`. Include that folder in your backups. It is useless to anyone without the password.
- Photos you download from the vault are ordinary, unencrypted files.
- While a person is in the vault, new photos of them are not recognised, and their face can show up under **Faces without a
  name**. Folders you sorted earlier keep their name.
- You can leave a person's card in People and move only the photos. Their reference photos then stay in `data/People` unencrypted.
- Erased originals are written over, but solid-state drives and earlier backups can keep old data that no app can reach. For
  protection against someone who takes the drive, use full-disk encryption as well.
- Anyone who opens the data folder can see that there is a vault, and the size and number of its files.

A random 256-bit key encrypts everything. It is stored only in wrapped form, once under the password and once under the
recovery code, each stretched with Argon2id (256 MB, 3 passes). Files are AES-256-GCM in 1 MB pieces, each with its place and
an end mark, so any change is noticed and a video plays from any point without a decrypted copy on disk. The code has not
been reviewed by an outside security expert.

</details>

## How it works

```mermaid
flowchart LR
    A[Photos and videos] --> B[Find faces]
    B --> C[Describe each face<br>with two networks]
    D[Your photos<br>of one person] --> E[Train a small model<br>on your GPU]
    C --> F{Is it them?}
    E --> F
    F -->|Yes| G[Sorted folder]
    F -->|Not sure| H[Ask you]
    H --> E
```

| Task | Model |
|---|---|
| Find faces | SCRFD-10G at two scales, for selfies and distant faces |
| Describe faces | AdaFace IR-101 (WebFace12M) and LVFace ViT-B (Glint360K), combined |
| Recognise a person | A small network trained for each person (low-rank adapter and several learned appearances) |
| Group unnamed faces | Label propagation over a nearest-neighbour graph |
| Search and collections | SigLIP 2 Large |
| Read text | PP-OCRv6 small, with a PP-OCRv5 model for Hindi and other Devanagari scripts |
| Answer questions | Qwen3.5 2B, loaded for the question and unloaded two minutes later |
| Find duplicates | A picture fingerprint, confirmed by SigLIP 2 and a direct comparison of both pictures |
| Name places | The nearest town in GeoNames, stored on your computer |

The large recognition networks learned from millions of faces, and retraining them on a few dozen photos would make them
worse. VisageFolio trains a small network on top instead. For each person it:

1. makes up to 12 versions of every photo, most of them harder (darker, blurred, smaller, partly covered);
2. sets aside any photo that looks like someone else, and tells you;
3. trains against about 9,000 photos of strangers, plus the faces you rejected and the people standing next to them;
4. repeats this with some photos held out, to measure accuracy on photos it has not seen;
5. compares the result with a plain average-face match, and keeps whichever is better.

<details>
<summary><b>Where dates and places come from</b></summary>

The date is the one the camera saved. Without it, VisageFolio tries a date printed on the picture, another copy of the
photo, a nearly identical photo, the file name, and last the date of the file, unless that only shows when the file was
copied. Messaging apps remove the date from photos they send. If nothing is left, the photo is listed under **No date**.

A place comes from the position the camera saved, or from another copy of the photo. A photo without either takes the
place of one taken within two hours, or of photos before and after it that agree. You can set or correct any place, and
your choice always stays.

</details>

<details>
<summary><b>How your files are protected when sorting and deleting</b></summary>

- Existing files are never overwritten; a clash becomes `IMG_1 (2).jpg`.
- Uncertain matches stay where they are.
- RAW twins, `.xmp`, `.aae`, `.json` and Live Photo files travel with their photo.
- Across disks, the original is deleted only after the copy's checksum matches.
- Every sort can be undone from the history, and an interrupted one is repaired at the next start.
- A photo showing two chosen people is moved to the first person's folder and copied to the second's.
- **Remove from the app** leaves the file where it is. **Move to Trash** puts it in `data/Trash/` until you restore it.
  **Delete forever** cannot be undone. The app never erases a photo on its own.
- RAW and sidecar files next to a deleted photo, and copies in other folders, are left alone.
- Setting photos aside moves them to `data/Set aside/`. Exact copies are compared byte for byte first.

</details>

## Accuracy

Measured with `uv run visagefolio benchmark` on Labeled Faces in the Wild, a public set of news photos. It teaches 12
people one at a time, then sorts each one's remaining photos out of about 5,000 photos of other people. Nobody in the
test is among the strangers used for training.

| Photos given | Test photos | Filed correctly | Filed or asked about | Wrongly filed |
|---:|---|---:|---:|---:|
| 3 | original | 99.7% | 99.8% | 1 in 59,440 |
| 3 | degraded | 99.2% | 99.7% | 1 in 59,440 |
| 5 | original | 99.8% | 99.9% | 1 in 59,440 |
| 5 | degraded | 99.6% | 99.8% | 1 in 59,440 |
| 10 | original | 99.9% | 99.9% | 1 in 59,440 |
| 10 | degraded | 99.5% | 99.9% | 1 in 59,440 |

Training took 5 to 10 seconds per person on an RTX 3050 6 GB Laptop GPU.

**Expect lower numbers on a family library.** Young children, close relatives, twins and photos taken decades apart are
harder than news photos of adults, and this set does not represent all ethnicities and ages equally. That is what the
questions under **Improve accuracy** are for, and why sorting shows a preview and can be undone.

<details>
<summary><b>More tests and known limits</b></summary>

- **Hard photos.** Telling 1,585 strangers apart in darkened, blurred and shrunken photos, allowing one false match in
  100,000, the current pair of face models misses 2.2% of the true matches. The pair used before version 1.5 missed 4.3%.
- **Text reading** got all 1,180 words right on eight made-up phone screens, in light and dark. Handwriting, curved signs
  and blurred text are much harder. It cannot read Bengali.
- **Answers about a photo** come from a small model and can be wrong, so do not rely on them for anything that matters. It
  reads English and Hindi well and Bengali with mistakes. It is told to use only the names you have given and not to
  recognise anyone by their face: in 45 test questions about public figures it named nobody.
- **Search** was checked on 200 captioned public photos mixed into a library of 538. Searching for a photo's own caption put
  that photo first 164 times, and in the first ten 193 times. It is a small test, so treat it as a rough guide.

</details>

## Privacy

The app listens on `127.0.0.1` only and refuses requests from other websites. It goes online only to download what a
feature needs, once, when you turn it on. Photos, faces and models stay in the `data` folder. Set `VISAGEFOLIO_HOME` to
keep that folder elsewhere.

Face data is sensitive. Use VisageFolio on photos you have the right to organise.

## FAQ

**Does it upload my photos?**
No. Everything runs on your own computer, and it works without the internet after setup.

**Can I use it instead of face grouping in a cloud gallery?**
Yes, for photos stored on your computer. It has no phone app and does not sync devices.

**Does it work without an NVIDIA GPU?**
It is made for one. The face models can fall back to the CPU, but that is slow and not tested.

**Does it run on Windows or macOS?**
It is developed and tested on Linux only. Reports from other systems are welcome.

**How many photos do I need to teach it someone?**
Three can be enough. Ten or more varied ones are better, and your answers under Improve accuracy help most.

**How large can my library be?**
It has been tested with more than 40,000 photos and videos on a 6 GB laptop GPU.

**Will it change or move my originals?**
Only when you ask it to sort, delete, set aside or lock photos away. Scanning only reads them.

**It says the GPU is out of memory. What now?**
Close other programs that use the graphics card, such as games or other AI tools, and try again.

## Development

```bash
uv run pytest                               # GPU tests are skipped when the models are missing
uv run visagefolio benchmark                # accuracy on public photos
cd web && npm install && npm run build      # rebuild the interface into src/visagefolio/ui
```

```
src/visagefolio/   the app: FastAPI server, face models, training, search, sorting and vault
web/               the interface: React, TypeScript and Vite
tests/             tests with made-up photos and people
```

Found a bug or have an idea? [Open an issue](https://github.com/TakMashhido/VisageFolio/issues). Please do not attach
private photos. Security problems go to [the address in SECURITY.md](SECURITY.md).

If VisageFolio helps you, a star makes it easier for others to find.

## License

The code is released under the [MIT license](LICENSE). The AI models are downloaded from their authors and have their own terms:

- The InsightFace detector is for **non-commercial research use**, and AdaFace asks users to follow the licence of its
  training data. Check those terms before any commercial use.
- LVFace is under the MIT licence. SigLIP 2, PP-OCR and Qwen3.5 are under Apache 2.0.
- Town names come from [GeoNames](https://www.geonames.org) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), and
  the map outline from [Natural Earth](https://www.naturalearthdata.com), in the public domain.
- The Montserrat and Poppins fonts are under the [SIL Open Font License](LICENSES).
- The screenshots show [public-domain photos](docs/images/CREDITS.md).

---

<div align="center">

© [Koustav Kumar Mondal](https://koustavmondal.com) · [koustavmondal.com](https://koustavmondal.com) · [contact@koustavmondal.com](mailto:contact@koustavmondal.com)

</div>
