//! A camera picture's thumbnail from the preview the camera put inside the file, instead of the whole picture decoded.
//!
//! WHY. The shell makes the thumbnail of a camera JPEG or a RAW file by decoding the full picture: measured on this project's
//! `thumb_probe` (2026-12-01, 256 px, files already in the system's cache), 137 ms for an 18 MB Sony JPEG and 76 ms for its ARW,
//! one file after the other (the shell does not make two at once: a folder of 40 JPEGs took 6.3 s). The same files carry a ready
//! JPEG preview of about 1600 x 1080 (a JPEG's Multi-Picture block, a RAW's preview directory); reading only the file's head and
//! that preview and decoding it took 7 ms, on as many threads as there are workers.
//!
//! WHAT IT TAKES. Only files that name such a preview: a JPEG with an MPF block or an EXIF thumbnail directory, a TIFF-based RAW
//! or a Canon CR3 (`handles`). Of the previews named, the smallest one that is still at least as large as the size asked for. A preview smaller
//! than `MIN_SIDE` is never taken: the 160 x 120 thumbnail of the EXIF block is drawn with black bars by many cameras. When there
//! is no such preview, or anything about the file is not as expected, the answer is `None` and the shell makes the thumbnail as
//! before. The picture is turned upright by the orientation the file's own first directory states, as the shell does. A CR3 shot
//! with HDR PQ keeps HEVC pictures instead of JPEGs; Windows' HEIF codec decodes those (`hevc_thumbnail`).
//!
//! NOT TRIED: cameras other than Sony (the directory layout is the standard one, but only Sony's files were at hand) and, for
//! CR3, cameras other than a Canon EOS R5; a preview whose colours differ from the main picture's; a CR3's HEVC pictures on a PC
//! without the HEVC Video Extensions. `set_enabled(false)` (the `own_thumbnails` setting) leaves every thumbnail to the shell again.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::thumbs::Bgra;

/// How much of the file's beginning is read to find the directories.
const HEAD: usize = 256 * 1024;
/// A preview smaller than this on its long side is not used (see the module's notes).
const MIN_SIDE: u32 = 320;
/// A preview larger than this in bytes is not read (a full-size JPEG inside a RAW: the shell's way is no slower then).
const MAX_BYTES: usize = 24 << 20;

static ENABLED: AtomicBool = AtomicBool::new(true);

/// Settings › `own_thumbnails`: off leaves every thumbnail to the shell.
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

/// Whether the own-thumbnail setting is on (the other own thumbnail makers of this crate follow it).
pub(crate) fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Whether a file of this name may carry a preview this module reads (by its extension only: nothing is opened).
pub fn handles(path: &Path) -> bool {
    enabled()
        && path.extension().and_then(|e| e.to_str()).is_some_and(|e| ["jpg", "jpeg", "arw", "cr2", "cr3", "nef", "dng"].iter().any(|k| e.eq_ignore_ascii_case(k)))
}

/// The file's embedded preview, its long side at most `size` and turned upright; `None` when the file has none that fits.
pub fn thumbnail(path: &Path, size: u32) -> Option<Bgra> {
    #[cfg(target_os = "linux")]
    {
        return preview_rgba(path, size).map(|img| crate::thumbnails::to_bgra(&img));
    }
    #[cfg(not(target_os = "linux"))]
    thumbnail_windows(path, size)
}

#[cfg(target_os = "linux")]
pub(crate) fn preview_rgba(path: &Path, size: u32) -> Option<image::RgbaImage> {
    let size = size.max(16);
    let (jpeg, orientation, _) = read_best_preview(path, size)?;
    std::panic::catch_unwind(move || {
        use image::ImageDecoder;
        let mut decoder = image::codecs::jpeg::JpegDecoder::new(std::io::Cursor::new(jpeg)).ok()?;
        let mut limits = image::Limits::default();
        limits.reserve(decoder.total_bytes()).ok()?;
        decoder.set_limits(limits).ok()?;
        let mut img = image::DynamicImage::from_decoder(decoder).ok()?;
        if let Some(o) = image::metadata::Orientation::from_exif(orientation) {
            img.apply_orientation(o);
        }
        Some(crate::thumbnails::fit(img.into_rgba8(), size))
    })
    .ok()
    .flatten()
}

fn read_best_preview(path: &Path, size: u32) -> Option<(Vec<u8>, u8, bool)> {
    let mut file = File::open(path).ok()?;
    let total = file.metadata().ok()?.len();
    let mut head = vec![0u8; HEAD.min(total as usize)];
    file.read_exact(&mut head).ok()?;
    let found = previews(&head)?;
    // each preview's size from its own first bytes; the smallest one that is large enough
    let mut best: Option<(u32, u64, usize)> = None;
    for (at, len) in found.jpegs {
        if len < 1024 || len > MAX_BYTES || at.checked_add(len as u64).is_none_or(|end| end > total) {
            continue;
        }
        let mut start = vec![0u8; len.min(64 * 1024)];
        if file.seek(SeekFrom::Start(at)).is_err() || file.read_exact(&mut start).is_err() {
            continue;
        }
        let Ok((w, h)) = image::ImageReader::with_format(std::io::Cursor::new(&start), image::ImageFormat::Jpeg).into_dimensions() else { continue };
        let side = w.max(h);
        // a JPEG's preview has to have the picture's own proportions (see `same_shape`)
        if found.main.is_some_and(|main| !same_shape(main, (w, h))) {
            continue;
        }
        if side >= size.max(MIN_SIDE) && best.is_none_or(|(b, _, _)| side < b) {
            best = Some((side, at, len));
        }
    }
    let (_, at, len) = best?;
    let mut jpeg = vec![0u8; len];
    file.seek(SeekFrom::Start(at)).ok()?;
    file.read_exact(&mut jpeg).ok()?;
    Some((jpeg, found.orientation, found.main.is_none()))
}

#[cfg(not(target_os = "linux"))]
fn thumbnail_windows(path: &Path, size: u32) -> Option<Bgra> {
    let size = size.max(16);
    let Some((jpeg, orientation, raw)) = read_best_preview(path, size) else {
        return hevc_thumbnail(path, size);
    };
    let dng = path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("dng"));
    // (a broken preview must not take the worker down: a decoder's panic is an answer of "none" here)
    std::panic::catch_unwind(move || {
        use image::ImageDecoder;
        let (mut img, profile) = if dng && let Some(rgba) = dng_jpeg(&jpeg) {
            (image::DynamicImage::ImageRgba8(rgba), None)
        } else {
            let mut decoder = image::codecs::jpeg::JpegDecoder::new(std::io::Cursor::new(jpeg)).ok()?;
            // Keep ImageReader::decode's allocation limit when reading the profile separately.
            let mut limits = image::Limits::default();
            limits.reserve(decoder.total_bytes()).ok()?;
            decoder.set_limits(limits).ok()?;
            let profile = decoder.icc_profile().ok().flatten();
            (image::DynamicImage::from_decoder(decoder).ok()?, profile)
        };
        if let Some(o) = image::metadata::Orientation::from_exif(orientation) {
            img.apply_orientation(o);
        }
        // A camera's JPEG can have a different profile from its container. Transform only the fitted preview.
        if let Some(profile) = profile.filter(|p| p.get(16..20) == Some(b"RGB ")) {
            if img.width().max(img.height()) > size {
                img = img.resize(size, size, image::imageops::FilterType::Triangle);
            }
            if let Some(rgb) = img.as_rgb8() {
                let (w, h) = rgb.dimensions();
                if let Some(rgba) = crate::pane_picture::profile_to_srgb(&profile, w, h, rgb.as_raw(), 8)
                    .and_then(|pixels| image::RgbaImage::from_raw(w, h, pixels))
                {
                    return Some(crate::look::decode::bgra_within(rgba, size));
                }
            }
        }
        if raw {
            return Some(crate::look::decode::raw_jpeg_within(img.into_rgba8(), size));
        }
        Some(crate::look::decode::bgra_within(img.into_rgba8(), size))
    })
    .ok()
    .flatten()
}

// Small DNG screen JPEGs show colour differences at edges
// before we even resize (#2171). Use the Windows JPEG decoder at native size.
// Keep tagged pictures on the existing profile and EXIF paths.
#[cfg(not(target_os = "linux"))]
pub(crate) fn dng_jpeg(bytes: &[u8]) -> Option<image::RgbaImage> {
    use image::ImageDecoder;
    use windows::Win32::Graphics::Imaging::{
        CLSID_WICImagingFactory, CLSID_WICJpegDecoder, GUID_WICPixelFormat32bppRGBA, IWICBitmapDecoder, IWICImagingFactory,
        WICBitmapDitherTypeNone, WICBitmapPaletteTypeCustom, WICDecodeMetadataCacheOnDemand,
    };
    use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance};

    if bytes.len() > 4 << 20 || !bytes.starts_with(b"\xff\xd8\xff\xe0\0\x10JFIF\0") {
        return None;
    }
    let mut header = image::codecs::jpeg::JpegDecoder::new(std::io::Cursor::new(bytes)).ok()?;
    let (w, h) = header.dimensions();
    if w.max(h) > 2048 || header.color_type() != image::ColorType::Rgb8
        || header.icc_profile().ok()?.is_some() || header.exif_metadata().ok()?.is_some()
    {
        return None;
    }
    crate::shell::ensure_com();
    unsafe {
        let factory: IWICImagingFactory = CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER).ok()?;
        let stream = factory.CreateStream().ok()?;
        stream.InitializeFromMemory(bytes).ok()?;
        let decoder: IWICBitmapDecoder = CoCreateInstance(&CLSID_WICJpegDecoder, None, CLSCTX_INPROC_SERVER).ok()?;
        decoder.Initialize(&stream, WICDecodeMetadataCacheOnDemand).ok()?;
        let frame = decoder.GetFrame(0).ok()?;
        let (mut width, mut height) = (0, 0);
        frame.GetSize(&mut width, &mut height).ok()?;
        if (width, height) != (w, h) {
            return None;
        }
        let converter = factory.CreateFormatConverter().ok()?;
        converter.Initialize(&frame, &GUID_WICPixelFormat32bppRGBA, WICBitmapDitherTypeNone, None, 0.0, WICBitmapPaletteTypeCustom).ok()?;
        let mut image = image::RgbaImage::new(w, h);
        converter.CopyPixels(std::ptr::null(), w * 4, image.as_mut()).ok()?;
        Some(image)
    }
}

/// What a file's head names: where its JPEG previews are (offset in the file, length) and the picture's orientation (1 to 8).
struct Previews {
    jpegs: Vec<(u64, usize)>,
    orientation: u8,
    /// A JPEG's own width and height: its previews are checked against them. `None` for a RAW file.
    main: Option<(u32, u32)>,
    /// A CR3's HEVC pictures (shot with HDR PQ), taken when no JPEG fits.
    #[cfg_attr(target_os = "linux", allow(dead_code))]
    hevc: Vec<Hevc>,
}

/// An HEVC picture of a CR3: where its boxes begin in the file, their length, and the size the camera states (the picture itself is
/// coded a little larger, see `hevc_thumbnail`).
#[derive(Clone, Copy, Debug)]
#[cfg_attr(target_os = "linux", allow(dead_code))]
struct Hevc {
    at: u64,
    len: usize,
    width: u32,
    height: u32,
}

/// Whether a preview has the proportions of the picture it stands for (within 2 %).
///
/// WHY. A JPEG can be edited by a program that writes the new picture and leaves the old preview in place: a cropped or turned
/// photo would then show its old self as the thumbnail. A preview of another shape than the picture is such a leftover (or a
/// thumbnail with bars) and is not used; the shell then decodes the picture itself. It does not catch an edit that keeps the
/// shape (a colour change): programs that keep a Multi-Picture block while rewriting the picture are rare, and the block's
/// offsets would be wrong after it, which fails the read. A RAW file is not edited in place, so it is not checked.
fn same_shape(main: (u32, u32), preview: (u32, u32)) -> bool {
    if main.0 == 0 || main.1 == 0 || preview.0 == 0 || preview.1 == 0 {
        return false;
    }
    let (a, b) = (main.0 as f64 / main.1 as f64, preview.0 as f64 / preview.1 as f64);
    ((a - b).abs() / a) < 0.02
}

/// Reads the directories in a file's head. `None` when it is neither a JPEG with an EXIF or MPF block nor a TIFF-based file.
fn previews(head: &[u8]) -> Option<Previews> {
    if head.starts_with(&[0xFF, 0xD8]) {
        // a JPEG: the EXIF block (APP1 "Exif\0\0", then a TIFF header) and the Multi-Picture block (APP2 "MPF\0"), both before the
        // picture's own data begins
        let mut jpegs = Vec::new();
        let mut orientation = 1;
        let mut main = None;
        let mut i = 2;
        while i + 4 <= head.len() && head[i] == 0xFF {
            let marker = head[i + 1];
            if marker == 0xDA {
                break;
            }
            let len = u16::from_be_bytes([head[i + 2], head[i + 3]]) as usize;
            let end = (i + 2 + len).min(head.len());
            // the picture's own size: a start-of-frame segment (all of 0xC0..0xCF but the three that are tables)
            if (0xC0..=0xCF).contains(&marker) && ![0xC4, 0xC8, 0xCC].contains(&marker) && i + 9 <= head.len() {
                let (h, w) = (u16::from_be_bytes([head[i + 5], head[i + 6]]), u16::from_be_bytes([head[i + 7], head[i + 8]]));
                main = Some((w as u32, h as u32));
            }
            if marker == 0xE1 && head.get(i + 4..i + 10) == Some(b"Exif\0\0") {
                let base = i + 10;
                if let Some(t) = head.get(base..end) {
                    orientation = tiff_orientation(t).unwrap_or(1);
                    jpegs.extend(tiff_jpegs(t).into_iter().map(|(o, l)| ((base + o) as u64, l)));
                }
            }
            if marker == 0xE2 && head.get(i + 4..i + 8) == Some(b"MPF\0") {
                let base = i + 8;
                if let Some(t) = head.get(base..end) {
                    jpegs.extend(mp_entries(t).into_iter().map(|(o, l)| ((base + o) as u64, l)));
                }
            }
            i += 2 + len;
        }
        // (a picture whose size was not found in the head cannot be checked against its previews: left to the shell)
        return (!jpegs.is_empty() && main.is_some()).then_some(Previews { jpegs, orientation, main, hevc: Vec::new() });
    }
    if head.starts_with(b"II\x2a\0") || head.starts_with(b"MM\0\x2a") {
        let mut jpegs: Vec<(u64, usize)> = tiff_jpegs(head).into_iter().map(|(o, l)| (o as u64, l)).collect();
        jpegs.extend(cr2_preview(head));
        return (!jpegs.is_empty()).then(|| Previews { jpegs, orientation: tiff_orientation(head).unwrap_or(1), main: None, hevc: Vec::new() });
    }
    if head.get(4..12) == Some(b"ftypcrx ") {
        return cr3_previews(head);
    }
    None
}

/// Canon's box inside a CR3's `moov` that holds the file's TIFF directories (CMT1 is the first, with the orientation).
const CR3_CANON_UUID: [u8; 16] = [0x85, 0xc0, 0xb6, 0x87, 0x82, 0x0f, 0x11, 0xe0, 0x81, 0x11, 0xf4, 0xce, 0x46, 0x2b, 0x6a, 0x48];
/// The box of a CR3 that holds its PRVW preview.
const CR3_PREVIEW_UUID: [u8; 16] = [0xea, 0xf4, 0x2b, 0x5e, 0x1c, 0x98, 0x4b, 0x88, 0xb9, 0xfb, 0xb7, 0xdc, 0x40, 0x6e, 0x4d, 0x16];

// The camera is in CMT1 and the lens and exposure are in CMT2. Only return
// complete directories inside Canon's metadata box, never the preview JPEG's EXIF.
pub(crate) fn cr3_directories(head: &[u8]) -> Option<(&[u8], &[u8])> {
    if head.get(4..12)? != b"ftypcrx " { return None; }
    let moov = iso_boxes(head, 0, head.len()).into_iter().find(|b| &b.kind == b"moov")?;
    let end = moov.end.min(head.len() as u64) as usize;
    let canon = iso_boxes(head, moov.body, end).into_iter().find(|b| {
        &b.kind == b"uuid" && b.end >= (b.body + 16) as u64
            && head.get(b.body..b.body + 16) == Some(&CR3_CANON_UUID[..])
    })?;
    let end = canon.end.min(end as u64) as usize;
    let boxes = iso_boxes(head, canon.body + 16, end);
    let directory = |kind: &[u8; 4]| {
        let b = boxes.iter().find(|b| &b.kind == kind && b.end <= end as u64)?;
        head.get(b.body..b.end as usize)
    };
    Some((directory(b"CMT1")?, directory(b"CMT2")?))
}

// A Canon CR3 is not a TIFF but an ISO media file (the boxes of an MP4), so the TIFF reading above never matched it and every CR3
// was left to the shell. Its 1620 x 1080 JPEG preview is in a `uuid` box of its own between `moov` and the picture data, and the
// orientation is in the first TIFF directory (CMT1) of Canon's `uuid` box inside `moov`. In an EOS R5's files the preview begins
// about 95 KB into the file, inside `HEAD`. The layout is the one https://github.com/lclevy/canon_cr3 describes.
fn cr3_previews(head: &[u8]) -> Option<Previews> {
    let to = |b: &IsoBox| b.end.min(head.len() as u64) as usize;
    let (mut jpegs, mut hevc, mut orientation) = (Vec::new(), Vec::new(), 1);
    for top in iso_boxes(head, 0, head.len()) {
        let uuid = head.get(top.body..top.body + 16);
        match &top.kind {
            b"moov" => {
                for canon in iso_boxes(head, top.body, to(&top)) {
                    if &canon.kind == b"uuid" && head.get(canon.body..canon.body + 16) == Some(&CR3_CANON_UUID[..]) {
                        for inner in iso_boxes(head, canon.body + 16, to(&canon)) {
                            match &inner.kind {
                                b"CMT1" => orientation = tiff_orientation(&head[inner.body..to(&inner)]).unwrap_or(1),
                                // (with HDR PQ the THMB is a 320 x 214 HEVC picture; otherwise a 160 x 120 JPEG, too small to use)
                                b"THMB" => hevc.extend(cr3_hevc(head, inner.body, inner.end)),
                                _ => {}
                            }
                        }
                    }
                }
            }
            // 8 bytes of Canon's own, then the PRVW box: 12 bytes (the width and height among them), the JPEG's length, the JPEG
            b"uuid" if uuid == Some(&CR3_PREVIEW_UUID[..]) => {
                let Some(prvw) = iso_boxes(head, top.body + 24, to(&top)).into_iter().next().filter(|b| &b.kind == b"PRVW") else {
                    continue;
                };
                let Some(len) = head.get(prvw.body + 12..prvw.body + 16) else { continue };
                let (at, len) = (prvw.body + 16, u32::from_be_bytes([len[0], len[1], len[2], len[3]]) as usize);
                // (the JPEG has to begin where it should and end inside its box)
                if head.get(at..).is_some_and(|j| j.starts_with(&[0xFF, 0xD8])) && at as u64 + len as u64 <= prvw.end.min(top.end) {
                    jpegs.push((at as u64, len));
                } else {
                    hevc.extend(cr3_hevc(head, prvw.body, prvw.end.min(top.end)));
                }
            }
            // (the picture data: nothing that names a preview comes after it)
            b"mdat" => break,
            _ => {}
        }
    }
    (!jpegs.is_empty() || !hevc.is_empty()).then_some(Previews { jpegs, orientation, main: None, hevc })
}

/// The HEVC picture of a CR3's THMB or PRVW box whose contents begin at `body` and whose box ends at `end`: a box of the second
/// version, written with HDR PQ, holds the version, 2 bytes, the width and height, 2 bytes, the picture's length, then the picture,
/// which begins with a `CISZ` box. `None` for a box of the first version (a JPEG) or one that is not as expected.
fn cr3_hevc(head: &[u8], body: usize, end: u64) -> Option<Hevc> {
    let f = head.get(body..body + 16)?;
    let be16 = |i: usize| u16::from_be_bytes([f[i], f[i + 1]]) as u32;
    let (at, len) = (body + 16, u32::from_be_bytes([f[12], f[13], f[14], f[15]]) as usize);
    let (width, height) = (be16(6), be16(8));
    (f[0] == 1 && width > 0 && height > 0 && head.get(at + 4..at + 8) == Some(b"CISZ") && at as u64 + len as u64 <= end)
        .then_some(Hevc { at: at as u64, len, width, height })
}

/// The thumbnail from a CR3's HEVC picture: the smallest one at least as large as asked, decoded by Windows' HEIF codec.
///
/// WHY. A CR3 shot with HDR PQ keeps no JPEG at all: its PRVW (1620 x 1080) and THMB (320 x 214) pictures are HEVC, 4:2:2 at 10
/// bits in BT.2020 with the PQ curve, so `cr3_previews` found nothing to read and every such file was left to the shell, which gave
/// no thumbnail (59 files of an EOS R5, 2026-12-23). Each picture carries the parts of a HEIF picture (`hvcC`, `colr`, `pixi`, and
/// the coded picture in `IMGD`), so they are put into a HEIF file in memory (`heif_of`) that Windows' HEIF decoder reads; it also
/// brings the PQ picture down to the ordinary range. Without the HEIF and HEVC Video Extensions there is no decoder and the answer is
/// `None`: the shell's thumbnail, as before. Measured on the same files (file already read once): about 45 ms from the THMB, which
/// serves sizes up to 320, and 180 to 210 ms from the PRVW; nearly all of it is the codec's decoding.
#[cfg(not(target_os = "linux"))]
fn hevc_thumbnail(path: &Path, size: u32) -> Option<Bgra> {
    // (only a CR3 keeps such pictures: no other file's head is read a second time)
    if !path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("cr3")) {
        return None;
    }
    let mut file = File::open(path).ok()?;
    let total = file.metadata().ok()?.len();
    let mut head = vec![0u8; HEAD.min(total as usize)];
    file.read_exact(&mut head).ok()?;
    let found = previews(&head)?;
    let pick = found
        .hevc
        .iter()
        .filter(|p| p.width.max(p.height) >= size.max(MIN_SIDE) && p.len <= MAX_BYTES && p.at.checked_add(p.len as u64).is_some_and(|e| e <= total))
        .min_by_key(|p| p.width.max(p.height))?;
    let mut picture = vec![0u8; pick.len];
    file.seek(SeekFrom::Start(pick.at)).ok()?;
    file.read_exact(&mut picture).ok()?;
    let rgba = decode_heif(&heif_of(&picture)?, pick.width, pick.height, size)?;
    let mut img = image::DynamicImage::ImageRgba8(rgba);
    if let Some(o) = image::metadata::Orientation::from_exif(found.orientation) {
        img.apply_orientation(o);
    }
    Some(crate::look::decode::bgra_within(img.into_rgba8(), size))
}

/// A HEIF file of one picture from the boxes a CR3 keeps it in (`CISZ`, `hvcC`, `colr`, `pixi`, `IMGD`): `hvcC`, `colr` and `pixi`
/// become the picture's properties as they are, `CISZ`'s coded size its `ispe`, and what `IMGD` holds its data. `None` when the
/// decoder's settings, the coded size or the coded picture is missing.
#[cfg(any(test, not(target_os = "linux")))]
fn heif_of(picture: &[u8]) -> Option<Vec<u8>> {
    let boxes = iso_boxes(picture, 0, picture.len());
    let contents = |kind: &[u8; 4]| boxes.iter().find(|b| &b.kind == kind && b.end <= picture.len() as u64).map(|b| &picture[b.body..b.end as usize]);
    let be32 = |b: &[u8], i: usize| b.get(i..i + 4).map(|v| u32::from_be_bytes([v[0], v[1], v[2], v[3]]));
    let cisz = contents(b"CISZ")?;
    let (coded_w, coded_h) = (be32(cisz, 4)?, be32(cisz, 8)?);
    // (IMGD: the coded picture's length, then the picture, its units each after a 4-byte length as `hvcC` says)
    let imgd = contents(b"IMGD")?;
    let data = imgd.get(4..4 + be32(imgd, 0)? as usize)?;
    let mut properties = vec![heif_box(b"hvcC", contents(b"hvcC")?), heif_full_box(b"ispe", 0, &[coded_w.to_be_bytes(), coded_h.to_be_bytes()].concat())];
    for kind in [b"colr", b"pixi"] {
        properties.extend(contents(kind).map(|c| heif_box(kind, c)));
    }
    // (each property of the picture by its place in `ipco`, counted from 1; only the decoder's settings are marked essential)
    let mut ipma = [1u32.to_be_bytes().as_slice(), &1u16.to_be_bytes(), &[properties.len() as u8]].concat();
    ipma.extend((1..=properties.len() as u8).map(|i| if i == 1 { 0x80 | i } else { i }));
    let ftyp = heif_box(b"ftyp", b"heic\0\0\0\0mif1heic");
    let meta = |offset: u32| {
        let iloc = [&[0x44, 0][..], &1u16.to_be_bytes(), &1u16.to_be_bytes(), &0u16.to_be_bytes(), &1u16.to_be_bytes(), &offset.to_be_bytes(), &(data.len() as u32).to_be_bytes()].concat();
        let infe = heif_full_box(b"infe", 2, &[&1u16.to_be_bytes()[..], &0u16.to_be_bytes(), b"hvc1", &[0]].concat());
        let body = [
            heif_full_box(b"hdlr", 0, &[&[0u8; 4][..], b"pict", &[0; 13]].concat()),
            heif_full_box(b"pitm", 0, &1u16.to_be_bytes()),
            heif_full_box(b"iloc", 0, &iloc),
            heif_full_box(b"iinf", 0, &[&1u16.to_be_bytes()[..], &infe].concat()),
            heif_box(b"iprp", &[heif_box(b"ipco", &properties.concat()), heif_full_box(b"ipma", 0, &ipma)].concat()),
        ];
        heif_full_box(b"meta", 0, &body.concat())
    };
    // (the data's place in the file follows `meta`, whose length does not depend on it)
    let offset = (ftyp.len() + meta(0).len() + 8) as u32;
    Some([ftyp, meta(offset), heif_box(b"mdat", data)].concat())
}

#[cfg(any(test, not(target_os = "linux")))]
fn heif_box(kind: &[u8; 4], contents: &[u8]) -> Vec<u8> {
    [&((contents.len() + 8) as u32).to_be_bytes()[..], kind, contents].concat()
}

/// A box with a version and (zero) flags before its contents.
#[cfg(any(test, not(target_os = "linux")))]
fn heif_full_box(kind: &[u8; 4], version: u8, contents: &[u8]) -> Vec<u8> {
    heif_box(kind, &[&[version, 0, 0, 0][..], contents].concat())
}

/// A HEIF file decoded by Windows (WIC), the coded picture's filler edge cut off to `width` x `height` (the picture is coded in whole
/// blocks: 1664 x 1088 for 1620 x 1080), shrunk to `size` on its long side. `None` without a decoder for it.
#[cfg(not(target_os = "linux"))]
fn decode_heif(heif: &[u8], width: u32, height: u32, size: u32) -> Option<image::RgbaImage> {
    use windows::Win32::Graphics::Imaging::*;
    use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance};
    use windows::core::Interface;
    crate::shell::ensure_com();
    unsafe {
        let f: IWICImagingFactory = CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER).ok()?;
        let stream = f.CreateStream().ok()?;
        stream.InitializeFromMemory(heif).ok()?;
        let dec = f.CreateDecoderFromStream(&stream, std::ptr::null(), WICDecodeMetadataCacheOnDemand).ok()?;
        let frame = dec.GetFrame(0).ok()?;
        let (mut fw, mut fh) = (0u32, 0u32);
        frame.GetSize(&mut fw, &mut fh).ok()?;
        let (w, h) = (width.min(fw), height.min(fh));
        let clip = f.CreateBitmapClipper().ok()?;
        clip.Initialize(&frame, &WICRect { X: 0, Y: 0, Width: w as i32, Height: h as i32 }).ok()?;
        // (the decoder gives 16-bit floating-point light; shrunk before it is turned into 8 bits, fewer pixels go through that,
        // 10 to 20 % sooner, and they are averaged while the light is still linear)
        let mut src: IWICBitmapSource = clip.cast().ok()?;
        let scale = (size as f64 / w.max(h) as f64).min(1.0);
        let (nw, nh) = (((w as f64 * scale).round() as u32).max(1), ((h as f64 * scale).round() as u32).max(1));
        if (nw, nh) != (w, h) {
            let scaler = f.CreateBitmapScaler().ok()?;
            scaler.Initialize(&src, nw, nh, WICBitmapInterpolationModeFant).ok()?;
            src = scaler.cast().ok()?;
        }
        let conv = f.CreateFormatConverter().ok()?;
        conv.Initialize(&src, &GUID_WICPixelFormat32bppBGRA, WICBitmapDitherTypeNone, None, 0.0, WICBitmapPaletteTypeCustom).ok()?;
        let src: IWICBitmapSource = conv.cast().ok()?;
        let mut data = vec![0u8; (nw * nh * 4) as usize];
        src.CopyPixels(std::ptr::null(), nw * 4, &mut data).ok()?;
        for px in data.chunks_exact_mut(4) {
            px.swap(0, 2);
        }
        image::RgbaImage::from_raw(nw, nh, data)
    }
}

// DirectLook chooses a larger minimum size than thumbnails. Share the PRVW ranges and CMT1
// orientation, leaving the candidate size and file length checks to the RAW preview reader.
#[cfg(not(target_os = "linux"))]
pub(crate) fn cr3_preview_ranges(file: &mut File) -> Option<(Vec<(u32, u32)>, Option<u8>)> {
    file.rewind().ok()?;
    let mut head = Vec::new();
    file.take(HEAD as u64).read_to_end(&mut head).ok()?;
    let found = cr3_previews(&head)?;
    let ranges = found.jpegs.into_iter().filter_map(|(at, len)| Some((at.try_into().ok()?, len.try_into().ok()?))).collect();
    Some((ranges, Some(found.orientation)))
}

/// One box of an ISO media file: its type, where its contents begin and where it ends as its size says (which may be past what was
/// read of the file).
struct IsoBox {
    kind: [u8; 4],
    body: usize,
    end: u64,
}

/// The boxes of an ISO media file whose headers lie between `from` and `to` in `b`, a bounded number of them. A box whose size
/// cannot be right ends the list.
fn iso_boxes(b: &[u8], from: usize, to: usize) -> Vec<IsoBox> {
    let to = to.min(b.len());
    let mut out = Vec::new();
    let mut at = from;
    while out.len() < 64 && at.checked_add(8).is_some_and(|e| e <= to) {
        let size = u32::from_be_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]) as u64;
        let kind = [b[at + 4], b[at + 5], b[at + 6], b[at + 7]];
        let (header, size) = match size {
            // (size 0: the box goes on to the end of the file)
            0 => (8, u64::MAX - at as u64),
            1 => match b.get(at + 8..at + 16).filter(|_| at + 16 <= to) {
                Some(l) => (16, u64::from_be_bytes([l[0], l[1], l[2], l[3], l[4], l[5], l[6], l[7]])),
                None => break,
            },
            n => (8, n),
        };
        if size < header {
            break;
        }
        let end = (at as u64).saturating_add(size);
        out.push(IsoBox { kind, body: at + header as usize, end });
        if end >= to as u64 {
            break;
        }
        at = end as usize;
    }
    out
}

// Canon CR2 stores its full JPEG in a single strip in IFD0. Later directories
// can describe the sensor data with the same compression tag (see also #598).
fn cr2_preview(head: &[u8]) -> Option<(u64, usize)> {
    if !head.starts_with(b"II*\0\x10\0\0\0CR\x02\0") {
        return None;
    }
    let tiff = Tiff::new(head)?;
    let entries = tiff.entries(16);
    let scalar = |tag, kind| {
        let (_, at) = entries.iter().find(|(id, _)| *id == tag)?;
        if tiff.u16(at + 2)? != kind || tiff.u32(at + 4)? != 1 {
            return None;
        }
        if kind == 3 { tiff.u16(at + 8).map(u32::from) } else { tiff.u32(at + 8) }
    };
    if scalar(259, 3)? != 6 {
        return None;
    }
    Some((u64::from(scalar(273, 4)?), scalar(279, 4)? as usize))
}

/// Reads numbers of a TIFF block in its own byte order. `None` for a block that does not begin as one.
struct Tiff<'a> {
    bytes: &'a [u8],
    little: bool,
}

impl<'a> Tiff<'a> {
    fn new(bytes: &'a [u8]) -> Option<Self> {
        match bytes.get(0..2)? {
            b"II" => Some(Self { bytes, little: true }),
            b"MM" => Some(Self { bytes, little: false }),
            _ => None,
        }
    }

    fn u16(&self, at: usize) -> Option<u16> {
        let b = self.bytes.get(at..at.checked_add(2)?)?;
        Some(if self.little { u16::from_le_bytes([b[0], b[1]]) } else { u16::from_be_bytes([b[0], b[1]]) })
    }

    fn u32(&self, at: usize) -> Option<u32> {
        let b = self.bytes.get(at..at.checked_add(4)?)?;
        Some(if self.little { u32::from_le_bytes([b[0], b[1], b[2], b[3]]) } else { u32::from_be_bytes([b[0], b[1], b[2], b[3]]) })
    }

    /// The entries of the directory at `ifd`: (tag, where its 12 bytes begin). Empty for a place that holds none.
    fn entries(&self, ifd: usize) -> Vec<(u16, usize)> {
        let Some(n) = self.u16(ifd) else { return Vec::new() };
        (0..n as usize).filter_map(|e| Some((self.u16(ifd + 2 + e * 12)?, ifd + 2 + e * 12))).collect()
    }

    /// The directory after the one at `ifd` (0: none).
    fn next(&self, ifd: usize) -> usize {
        self.u16(ifd).and_then(|n| self.u32(ifd + 2 + n as usize * 12)).unwrap_or(0) as usize
    }
}

/// The orientation (tag 0x0112) the first directory of a TIFF block states, when it is one of the eight.
pub(crate) fn tiff_orientation(t: &[u8]) -> Option<u8> {
    let tiff = Tiff::new(t)?;
    let ifd = tiff.u32(4)? as usize;
    let (_, at) = tiff.entries(ifd).into_iter().find(|(tag, _)| *tag == 0x0112)?;
    tiff.u16(at + 8).map(|v| v as u8).filter(|v| (1..=8).contains(v))
}

/// A DNG can use JPEG compression for both a rendered preview and the raw sensor data.
/// Only accept a reduced YCbCr picture in one strip, with the default (sRGB) or explicit
/// sRGB preview colour space. Leave raw planes, masks and other profiles to the shell.
fn dng_strip(tiff: &Tiff<'_>, entries: &[(u16, usize)]) -> Option<(usize, usize)> {
    let entry = |id: u16| entries.iter().find(|(tag, _)| *tag == id).map(|&(_, at)| at);
    let scalar = |id: u16| {
        let at = entry(id)?;
        if tiff.u32(at + 4)? != 1 {
            return None;
        }
        match tiff.u16(at + 2)? {
            3 => Some(u32::from(tiff.u16(at + 8)?)),
            4 => tiff.u32(at + 8),
            _ => None,
        }
    };
    if scalar(254)? != 1 || scalar(259)? != 7 || scalar(262)? != 6 || scalar(277)? != 3
        || (entry(284).is_some() && scalar(284)? != 1)
        || (entry(278).is_some() && scalar(278)? < scalar(257)?)
        || (entry(50970).is_some() && scalar(50970)? != 2)
        || entry(34675).is_some() || entry(347).is_some()
    {
        return None;
    }
    let bits = entry(258)?;
    if tiff.u16(bits + 2)? != 3 || tiff.u32(bits + 4)? != 3 {
        return None;
    }
    let at = tiff.u32(bits + 8)? as usize;
    if (0..3).any(|i| tiff.u16(at + i * 2) != Some(8)) {
        return None;
    }
    Some((scalar(273)? as usize, scalar(279)? as usize))
}

/// (offset, length) of each JPEG a TIFF block names (tags 0x201 and 0x202 or a DNG strip), offsets from the block's beginning: through the chain
/// of directories and the sub-directories they list (tag 0x14A, where some cameras keep their previews), a bounded number of them.
fn tiff_jpegs(t: &[u8]) -> Vec<(usize, usize)> {
    let Some(tiff) = Tiff::new(t) else { return Vec::new() };
    let mut out = Vec::new();
    let mut todo = vec![tiff.u32(4).unwrap_or(0) as usize];
    let mut seen = 0;
    let mut dng = false;
    while let Some(ifd) = todo.pop() {
        if ifd == 0 || seen >= 16 {
            continue;
        }
        seen += 1;
        let (mut off, mut len) = (None, None);
        let entries = tiff.entries(ifd);
        if seen == 1 {
            // DNGVersion lives in IFD0 even when the preview is in a SubIFD.
            dng = entries.iter().any(|&(tag, at)| tag == 50706 && tiff.u16(at + 2) == Some(1)
                && tiff.u32(at + 4) == Some(4) && t.get(at + 8) == Some(&1));
        }
        for &(tag, at) in &entries {
            match tag {
                0x201 => off = tiff.u32(at + 8),
                0x202 => len = tiff.u32(at + 8),
                0x14A => {
                    // one sub-directory is written in the entry itself, several at the place it points to
                    let count = tiff.u32(at + 4).unwrap_or(0) as usize;
                    if count == 1 {
                        todo.extend(tiff.u32(at + 8).map(|v| v as usize));
                    } else if let Some(list) = tiff.u32(at + 8) {
                        todo.extend((0..count.min(8)).filter_map(|k| tiff.u32(list as usize + k * 4)).map(|v| v as usize));
                    }
                }
                _ => {}
            }
        }
        if let (Some(o), Some(l)) = (off, len) {
            out.push((o as usize, l as usize));
        } else if dng {
            out.extend(dng_strip(&tiff, &entries));
        }
        todo.push(tiff.next(ifd));
    }
    out
}

/// (offset, length) of each preview in a Multi-Picture block's entry list (tag 0xB002), offsets from the block's own TIFF header.
/// The first entry is the picture itself (offset 0).
///
/// Only entries whose type is a large thumbnail (CIPA DC-007: 0x010001, 0x010002) are previews. An Ultra HDR photo has a second
/// entry of an undefined type (0) that is its gain map: a grey picture of the same shape, which was taken as the thumbnail. Other
/// types (a panorama's frames, a 3D picture's other view) are not previews either.
fn mp_entries(t: &[u8]) -> Vec<(usize, usize)> {
    let Some(tiff) = Tiff::new(t) else { return Vec::new() };
    let ifd = tiff.u32(4).unwrap_or(0) as usize;
    let mut out = Vec::new();
    for (tag, at) in tiff.entries(ifd) {
        if tag != 0xB002 {
            continue;
        }
        let (count, list) = (tiff.u32(at + 4).unwrap_or(0) as usize, tiff.u32(at + 8).unwrap_or(0) as usize);
        for k in 0..(count / 16).min(16) {
            let kind = tiff.u32(list + k * 16).unwrap_or(0) & 0x00FF_FFFF;
            let (size, offset) = (tiff.u32(list + k * 16 + 4).unwrap_or(0) as usize, tiff.u32(list + k * 16 + 8).unwrap_or(0) as usize);
            if matches!(kind, 0x01_0001 | 0x01_0002) && offset != 0 && size != 0 {
                out.push((offset, size));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A JPEG of `w` x `h` whose left half is red and right half green.
    fn halves_jpeg(w: u32, h: u32) -> Vec<u8> {
        let img = image::RgbImage::from_fn(w, h, |x, _| if x < w / 2 { image::Rgb([230, 20, 20]) } else { image::Rgb([20, 230, 20]) });
        let mut out = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 92).encode_image(&img).unwrap();
        out
    }

    /// A little-endian TIFF block whose first directory has the given orientation and names one JPEG at `at`, `len` bytes long.
    fn tiff_naming(orientation: u16, at: u32, len: u32) -> Vec<u8> {
        let mut t = b"II\x2a\0\x08\0\0\0".to_vec();
        t.extend_from_slice(&3u16.to_le_bytes());
        for (tag, kind, value) in [(0x0112u16, 3u16, orientation as u32), (0x0201, 4, at), (0x0202, 4, len)] {
            t.extend_from_slice(&tag.to_le_bytes());
            t.extend_from_slice(&kind.to_le_bytes());
            t.extend_from_slice(&1u32.to_le_bytes());
            t.extend_from_slice(&value.to_le_bytes());
        }
        t.extend_from_slice(&0u32.to_le_bytes());
        t
    }

    /// (a folder of its own for each test: they run side by side and each removes its folder at the end)
    fn temp(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let test = std::thread::current().name().unwrap_or("t").replace("::", "-");
        let dir = std::env::temp_dir().join(format!("rf-embedded-{}-{test}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join(name);
        std::fs::write(&p, bytes).unwrap();
        p
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn dng_jpeg_keeps_channels_and_leaves_metadata_to_the_regular_reader() {
        let jpeg = halves_jpeg(64, 32);
        let img = dng_jpeg(&jpeg).unwrap();
        assert_eq!(img.dimensions(), (64, 32));
        assert!(img.get_pixel(5, 5)[0] > 200 && img.get_pixel(58, 5)[1] > 200);
        assert!(dng_jpeg(&jpeg[..12]).is_none());
        assert!(dng_jpeg(&halves_jpeg(2049, 8)).is_none());
        let mut exif = b"Exif\0\0".to_vec();
        exif.extend(tiff_naming(6, 0, 0));
        let mut tagged = jpeg[..20].to_vec();
        tagged.extend([0xff, 0xe1]);
        tagged.extend(((exif.len() + 2) as u16).to_be_bytes());
        tagged.extend(exif);
        tagged.extend(&jpeg[20..]);
        assert!(dng_jpeg(&tagged).is_none());
    }

    #[test]
    fn only_a_single_jpeg_strip_in_the_first_cr2_directory_is_a_preview() {
        let jpeg = halves_jpeg(800, 600);
        let mut file = b"II*\0\x10\0\0\0CR\x02\0\0\0\0\0".to_vec();
        file.extend_from_slice(&3u16.to_le_bytes());
        for (tag, kind, value) in [(259u16, 3u16, 6u32), (273, 4, 512), (279, 4, jpeg.len() as u32)] {
            file.extend_from_slice(&tag.to_le_bytes());
            file.extend_from_slice(&kind.to_le_bytes());
            file.extend_from_slice(&1u32.to_le_bytes());
            file.extend_from_slice(&value.to_le_bytes());
        }
        file.resize(512, 0);
        file.extend_from_slice(&jpeg);
        let path = temp("strip.cr2", &file);
        let b = thumbnail(&path, 384).unwrap();
        assert_eq!((b.width, b.height), (384, 288));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());

        for (at, value) in [(8, 0), (26, 1), (34, 2), (46, 2)] {
            let mut other = file.clone();
            other[at] = value;
            assert!(previews(&other).is_none());
        }
    }

    fn iso_box(kind: &[u8; 4], contents: &[u8]) -> Vec<u8> {
        let mut b = ((contents.len() + 8) as u32).to_be_bytes().to_vec();
        b.extend_from_slice(kind);
        b.extend_from_slice(contents);
        b
    }

    #[test]
    fn canon_directories_must_fit_inside_the_metadata_box() {
        let mut canon = [&CR3_CANON_UUID[..], &iso_box(b"CMT1", b"body"), &iso_box(b"CMT2", b"lens")].concat();
        let file = |bytes: &[u8]| [iso_box(b"ftyp", b"crx "), iso_box(b"moov", &iso_box(b"uuid", bytes))].concat();
        assert_eq!(cr3_directories(&file(&canon)), Some((&b"body"[..], &b"lens"[..])));
        canon.pop();
        assert!(cr3_directories(&file(&canon)).is_none());
        canon.push(b's');
        canon[0] ^= 1;
        assert!(cr3_directories(&file(&canon)).is_none());
    }

    /// A CR3 laid out as an EOS R5 writes it: `ftyp`, `moov` with Canon's box and its CMT1 directory (orientation 6), the PRVW box
    /// with the 1620 x 1080 JPEG, then the picture data.
    fn cr3_with(preview_uuid: [u8; 16]) -> Vec<u8> {
        let jpeg = halves_jpeg(1620, 1080);
        let canon = [&CR3_CANON_UUID[..], &iso_box(b"CMT1", &tiff_naming(6, 0, 0))].concat();
        let mut prvw = vec![0, 0, 0, 0, 0, 1, 0x06, 0x54, 0x04, 0x38, 0, 1];
        prvw.extend_from_slice(&(jpeg.len() as u32).to_be_bytes());
        prvw.extend_from_slice(&jpeg);
        prvw.extend_from_slice(&[0; 7]);
        let preview = [&preview_uuid[..], &[0, 0, 0, 0, 0, 0, 0, 1], &iso_box(b"PRVW", &prvw)].concat();
        [iso_box(b"ftyp", b"crx \0\0\0\x01crx isom"), iso_box(b"moov", &iso_box(b"uuid", &canon)), iso_box(b"uuid", &preview), iso_box(b"mdat", &[0; 4096])]
            .concat()
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn directlook_uses_the_cr3_preview_and_its_orientation() {
        use crate::look::decode::{DecodedSource, decode_raw_preview};

        let file = cr3_with(CR3_PREVIEW_UUID);
        let path = temp("first.cr3", &file);
        let first = decode_raw_preview(&path, 2560).expect("the PRVW first frame");
        assert!(matches!(first.source, DecodedSource::EmbeddedJpeg));
        assert_eq!((first.width, first.height, first.orientation), (1080, 1620, 6));

        // The box still declares a JPEG but the file ends in the middle of it.
        let short = temp("short.cr3", &file[..file.len() / 2]);
        assert!(decode_raw_preview(&short, 2560).is_none());
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// A CR3 is an ISO media file, not a TIFF: its PRVW preview is found and turned by the orientation of its CMT1 directory.
    #[test]
    fn a_cr3_preview_is_read_and_turned_upright() {
        let file = cr3_with(CR3_PREVIEW_UUID);
        let p = temp("canon.cr3", &file);
        assert!(handles(&p));
        let b = thumbnail(&p, 256).expect("the PRVW preview");
        assert_eq!((b.width, b.height), (171, 256), "1620 x 1080 turned a quarter, within 256");
        let i = ((20 * b.width + b.width / 2) * 4) as usize;
        assert!(b.data[i + 2] > 180 && b.data[i + 1] < 80, "red (the preview's left half) is at the top");
        let _ = std::fs::remove_dir_all(p.parent().unwrap());

        // another box's JPEG is not the preview, and neither is a length that runs past the PRVW box or a file of another brand
        let mut other = cr3_with(CR3_PREVIEW_UUID);
        other[8..12].copy_from_slice(b"heic");
        assert!(previews(&other).is_none());
        let mut unknown = CR3_PREVIEW_UUID;
        unknown[15] ^= 1;
        assert!(previews(&cr3_with(unknown)).is_none());
        let mut long = file.clone();
        let at = long.windows(4).position(|w| w == b"PRVW").unwrap() + 16;
        let len = u32::from_be_bytes(long[at..at + 4].try_into().unwrap());
        long[at..at + 4].copy_from_slice(&(len + 8).to_be_bytes());
        assert!(previews(&long).is_none());
        let found = previews(&file).unwrap();
        assert_eq!((found.jpegs.len(), found.orientation), (1, 6));
    }

    /// The boxes a CR3 shot with HDR PQ keeps one HEVC picture in, its coded units made up.
    fn hevc_picture(coded: (u32, u32), units: &[u8]) -> Vec<u8> {
        let cisz = [&[0u8; 4][..], &coded.0.to_be_bytes(), &coded.1.to_be_bytes()].concat();
        let imgd = [&(units.len() as u32).to_be_bytes()[..], units].concat();
        [iso_box(b"CISZ", &cisz), iso_box(b"hvcC", b"settings"), iso_box(b"colr", b"nclx\0\x09\0\x10\0\x09\x80"), iso_box(b"pixi", &[0, 0, 0, 0, 3, 10, 10, 10]), iso_box(b"IMGD", &imgd)]
            .concat()
    }

    /// A THMB or PRVW box of the second version: the picture's stated size and length, then the picture.
    fn hevc_box(kind: &[u8; 4], (w, h): (u16, u16), picture: &[u8]) -> Vec<u8> {
        let fields = [&[1, 0, 0, 0, 0, 2][..], &w.to_be_bytes(), &h.to_be_bytes(), &[0xff, 0xff], &(picture.len() as u32).to_be_bytes()].concat();
        iso_box(kind, &[&fields[..], picture].concat())
    }

    /// A CR3 as an EOS R5 writes it with HDR PQ: orientation 8, a 320 x 214 HEVC THMB beside CMT1 and a 1620 x 1080 HEVC PRVW.
    fn cr3_hdr() -> Vec<u8> {
        let thmb = hevc_box(b"THMB", (320, 214), &hevc_picture((320, 256), b"\0\0\0\x03\x26\x01a"));
        let canon = [&CR3_CANON_UUID[..], &iso_box(b"CMT1", &tiff_naming(8, 0, 0)), &thmb].concat();
        let prvw = hevc_box(b"PRVW", (1620, 1080), &hevc_picture((1664, 1088), b"\0\0\0\x05\x26\x01abc"));
        let preview = [&CR3_PREVIEW_UUID[..], &[0, 0, 0, 0, 0, 0, 0, 1], &prvw].concat();
        [iso_box(b"ftyp", b"crx \0\0\0\x01crx isom"), iso_box(b"moov", &iso_box(b"uuid", &canon)), iso_box(b"uuid", &preview), iso_box(b"mdat", &[0; 4096])]
            .concat()
    }

    /// A CR3 shot with HDR PQ has no JPEG: its THMB and PRVW HEVC pictures are found instead, with the sizes the camera states.
    #[test]
    fn a_cr3_shot_with_hdr_pq_names_its_hevc_pictures() {
        let file = cr3_hdr();
        let found = previews(&file).expect("the HEVC pictures");
        assert!(found.jpegs.is_empty());
        assert_eq!(found.orientation, 8);
        assert_eq!(found.hevc.iter().map(|p| (p.width, p.height)).collect::<Vec<_>>(), [(320, 214), (1620, 1080)]);
        for p in &found.hevc {
            let picture = &file[p.at as usize..p.at as usize + p.len];
            assert!(picture[4..8] == *b"CISZ" && heif_of(picture).is_some());
        }

        // a box of the first version is not one, and neither is a picture that runs past its box
        let at = file.windows(4).position(|w| w == b"PRVW").unwrap() + 4;
        let mut first = file.clone();
        first[at] = 0;
        assert_eq!(previews(&first).unwrap().hevc.len(), 1);
        let mut long = file.clone();
        let len = u32::from_be_bytes(long[at + 12..at + 16].try_into().unwrap());
        long[at + 12..at + 16].copy_from_slice(&(len + 1).to_be_bytes());
        assert_eq!(previews(&long).unwrap().hevc.len(), 1);
    }

    /// The HEIF file made of a CR3's HEVC picture holds the camera's boxes as the picture's properties and its coded units as the
    /// data, where `iloc` says.
    #[test]
    fn a_hevc_picture_is_put_in_a_heif_file_as_it_is() {
        let units = b"\0\0\0\x05\x26\x01abc";
        let heif = heif_of(&hevc_picture((1664, 1088), units)).unwrap();
        assert_eq!(&heif[4..12], b"ftypheic");
        // (iloc: version and flags, sizes, item count, item, data reference, extent count, then the extent's offset and length)
        let iloc = heif.windows(4).position(|w| w == b"iloc").unwrap() + 4;
        let offset = u32::from_be_bytes(heif[iloc + 14..iloc + 18].try_into().unwrap()) as usize;
        let len = u32::from_be_bytes(heif[iloc + 18..iloc + 22].try_into().unwrap()) as usize;
        assert_eq!((&heif[offset - 4..offset], &heif[offset..offset + len]), (&b"mdat"[..], &units[..]));
        assert_eq!(offset + len, heif.len());
        assert!(heif.windows(16).any(|w| w == b"\0\0\0\x10hvcCsettings"));
        let ispe = [&b"\0\0\0\x14ispe\0\0\0\0"[..], &1664u32.to_be_bytes(), &1088u32.to_be_bytes()].concat();
        assert!(heif.windows(ispe.len()).any(|w| w == ispe));
        // one item with four properties, the decoder's settings essential
        assert!(heif.windows(15).any(|w| w == b"ipma\0\0\0\0\0\0\0\x01\0\x01\x04"));
        assert!(heif.windows(4).any(|w| w == [0x81, 2, 3, 4]));

        // without the decoder's settings, or with a coded picture longer than its box, there is nothing to decode
        let mut no_settings = hevc_picture((1664, 1088), units);
        let at = no_settings.windows(4).position(|w| w == b"hvcC").unwrap();
        no_settings[at + 3] = b'X';
        assert!(heif_of(&no_settings).is_none());
        let mut long = hevc_picture((1664, 1088), units);
        let at = long.windows(4).position(|w| w == b"IMGD").unwrap() + 4;
        long[at + 3] += 1;
        assert!(heif_of(&long).is_none());
    }

    /// A RAW-like file (a TIFF whose directory names a preview): the preview is found, shrunk to the size asked for and, with
    /// orientation 6, turned so that what was its left half is at the top.
    #[test]
    fn a_tiff_based_files_preview_is_read_shrunk_and_turned_upright() {
        let preview = halves_jpeg(1200, 800);
        let header = tiff_naming(6, 512, preview.len() as u32);
        let mut file = header.clone();
        file.resize(512, 0);
        file.extend_from_slice(&preview);
        file.extend_from_slice(&[0u8; 4096]);
        let p = temp("turned.arw", &file);
        assert!(handles(&p));
        let b = thumbnail(&p, 256).expect("a thumbnail");
        assert_eq!((b.width, b.height), (171, 256), "1200 x 800 turned a quarter is 800 x 1200, within 256");
        let px = |x: u32, y: u32| {
            let i = ((y * b.width + x) * 4) as usize;
            (b.data[i + 2], b.data[i + 1], b.data[i])
        };
        let (top, bottom) = (px(b.width / 2, 20), px(b.width / 2, b.height - 20));
        assert!(top.0 > 180 && top.1 < 80, "red (the preview's left half) is at the top: {top:?}");
        assert!(bottom.1 > 180 && bottom.0 < 80, "green is at the bottom: {bottom:?}");
        let _ = std::fs::remove_dir_all(p.parent().unwrap());
    }

    #[test]
    fn a_dng_subdirectory_can_hold_a_single_jpeg_strip() {
        let jpeg = halves_jpeg(960, 640);
        let mut file = b"II\x2a\0\x08\0\0\0".to_vec();
        let mut directory = |at: usize, fields: &[(u16, u16, u32, u32)]| {
            file.resize(at, 0);
            file.extend_from_slice(&(fields.len() as u16).to_le_bytes());
            for &(tag, kind, count, value) in fields {
                file.extend_from_slice(&tag.to_le_bytes());
                file.extend_from_slice(&kind.to_le_bytes());
                file.extend_from_slice(&count.to_le_bytes());
                file.extend_from_slice(&value.to_le_bytes());
            }
            file.extend_from_slice(&0u32.to_le_bytes());
        };
        directory(8, &[(274, 3, 1, 6), (330, 4, 1, 64), (50706, 1, 4, 0x0401)]);
        directory(64, &[
            (254, 4, 1, 1), (256, 4, 1, 960), (257, 4, 1, 640), (258, 3, 3, 256),
            (259, 3, 1, 7), (262, 3, 1, 6), (273, 4, 1, 512), (277, 3, 1, 3),
            (278, 4, 1, 640), (279, 4, 1, jpeg.len() as u32), (50970, 4, 1, 2),
        ]);
        file.resize(256, 0);
        file.extend_from_slice(&[8, 0, 8, 0, 8, 0]);
        file.resize(512, 0);
        file.extend_from_slice(&jpeg);
        let p = temp("strip.dng", &file);
        let b = thumbnail(&p, 384).unwrap();
        assert_eq!((b.width, b.height), (256, 384));
        let _ = std::fs::remove_dir_all(p.parent().unwrap());

        // The same JPEG must not be mistaken for a preview in another kind of directory.
        let value = |index: usize| 64 + 2 + index * 12 + 8;
        for (at, byte) in [
            (value(0), 0), (value(4), 1), (value(5), 3), (value(6) - 4, 2), (value(8), 0),
            (value(9) - 4, 2), (value(10), 3), (256, 16), (10 + 2 * 12 + 8, 0),
        ] {
            let mut bad = file.clone();
            bad[at] = byte;
            assert!(previews(&bad).is_none(), "byte {at}");
        }
        file[value(10) - 8..value(10) - 6].fill(0);
        assert_eq!(tiff_jpegs(&file), [(512, jpeg.len())]);
    }

    /// A preview that is too small for the size asked for, or too small to be trusted at all, is not used; neither is one whose
    /// place lies outside the file.
    #[test]
    fn a_preview_that_does_not_fit_gives_none() {
        let small = halves_jpeg(160, 120);
        let mut file = tiff_naming(1, 512, small.len() as u32);
        file.resize(512, 0);
        file.extend_from_slice(&small);
        let p = temp("small.dng", &file);
        assert!(thumbnail(&p, 96).is_none(), "the 160 px thumbnail with its black bars is never taken");
        let medium = halves_jpeg(800, 600);
        let mut file = tiff_naming(1, 512, medium.len() as u32);
        file.resize(512, 0);
        file.extend_from_slice(&medium);
        let p2 = temp("medium.dng", &file);
        assert!(thumbnail(&p2, 256).is_some());
        assert!(thumbnail(&p2, 1024).is_none(), "800 px is not enough for a 1024 px tile");
        let outside = tiff_naming(1, 9_000_000, 50_000);
        let p3 = temp("outside.nef", &outside);
        assert!(thumbnail(&p3, 256).is_none());
        let p4 = temp("plain.jpg", &halves_jpeg(1200, 800));
        assert!(thumbnail(&p4, 256).is_none(), "a JPEG with no EXIF and no MPF block names no preview");
        let _ = std::fs::remove_dir_all(p.parent().unwrap());
    }

    /// A JPEG whose Multi-Picture block names the main picture, then a second picture of the given MP type that follows it.
    fn multi_picture_jpeg(second_kind: u32) -> Vec<u8> {
        let main = halves_jpeg(96, 64);
        let preview = halves_jpeg(1616, 1080);
        // APP2 "MPF\0" + a TIFF block with one entry 0xB002 (two 16-byte records at offset 26: the main picture, then the preview)
        let mut mpf = b"II\x2a\0\x08\0\0\0".to_vec();
        mpf.extend_from_slice(&1u16.to_le_bytes());
        mpf.extend_from_slice(&0xB002u16.to_le_bytes());
        mpf.extend_from_slice(&7u16.to_le_bytes());
        mpf.extend_from_slice(&32u32.to_le_bytes());
        mpf.extend_from_slice(&26u32.to_le_bytes());
        mpf.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(mpf.len(), 26);
        let seg_len = 2 + 4 + mpf.len() + 32;
        // the preview's offset is counted from the MPF block's TIFF header, which begins 8 bytes into the segment (after SOI)
        let mpf_base = 2 + 8;
        let preview_at = 2 + 2 + seg_len + (main.len() - 2);
        for (kind, size, offset) in [(0x03_0000u32, main.len() as u32, 0u32), (second_kind, preview.len() as u32, (preview_at - mpf_base) as u32)] {
            mpf.extend_from_slice(&kind.to_le_bytes());
            mpf.extend_from_slice(&size.to_le_bytes());
            mpf.extend_from_slice(&offset.to_le_bytes());
            mpf.extend_from_slice(&0u32.to_le_bytes());
        }
        let mut file = vec![0xFF, 0xD8, 0xFF, 0xE2];
        file.extend_from_slice(&(seg_len as u16).to_be_bytes());
        file.extend_from_slice(b"MPF\0");
        file.extend_from_slice(&mpf);
        file.extend_from_slice(&main[2..]);
        assert_eq!(file.len(), preview_at);
        file.extend_from_slice(&preview);
        file
    }

    /// A camera JPEG: the Multi-Picture block after the EXIF block names the preview that follows the main picture.
    #[test]
    fn a_jpegs_multi_picture_preview_is_found() {
        let p = temp("camera.jpg", &multi_picture_jpeg(0x01_0002));
        let b = thumbnail(&p, 256).expect("the preview after the main picture");
        assert_eq!((b.width, b.height), (256, 171));
        let _ = std::fs::remove_dir_all(p.parent().unwrap());
    }

    /// An Ultra HDR photo: the second picture of its Multi-Picture block is the gain map (type 0), not a preview.
    #[test]
    fn an_ultra_hdr_gain_map_is_not_taken_for_a_preview() {
        let p = temp("ultrahdr.jpg", &multi_picture_jpeg(0));
        assert!(thumbnail(&p, 256).is_none(), "the shell makes the thumbnail from the picture itself");
        let _ = std::fs::remove_dir_all(p.parent().unwrap());
    }

    /// A preview of another shape than the picture (left behind by a crop, or drawn with bars) is not the picture's.
    #[test]
    fn a_preview_of_another_shape_than_its_jpeg_is_not_used() {
        assert!(same_shape((6000, 4000), (1616, 1080)), "a camera's 3:2 picture and its preview");
        assert!(same_shape((4000, 6000), (1080, 1616)));
        assert!(!same_shape((4000, 4000), (1616, 1080)), "cropped square, the old preview left in");
        assert!(!same_shape((6000, 4000), (1080, 1616)), "turned, the old preview left in");
        assert!(!same_shape((6000, 4000), (160, 120)), "a 4:3 thumbnail with bars for a 3:2 picture");
        assert!(!same_shape((0, 0), (1616, 1080)));
    }

    #[test]
    fn only_camera_types_are_handled_and_the_switch_turns_it_off() {
        assert!(handles(Path::new("a.JPG")) && handles(Path::new("b.arw")) && handles(Path::new("c.dng")));
        assert!(!handles(Path::new("d.png")) && !handles(Path::new("e.mp4")) && !handles(Path::new("noext")));
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn embedded_jpeg_uses_its_own_profile_and_the_containers_orientation() {
        use image::{ImageDecoder, ImageEncoder};
        let png = include_bytes!("../tests/data/linear16.png");
        let mut decoder = image::codecs::png::PngDecoder::new(std::io::Cursor::new(png)).unwrap();
        let linear = decoder.icc_profile().unwrap().unwrap();
        let img = image::RgbImage::from_pixel(400, 200, image::Rgb([128, 64, 32]));
        let mut broken = vec![0; 128];
        broken[16..20].copy_from_slice(b"RGB ");
        for (profile, expected) in [(linear, [99, 137, 188]), (broken, [32, 64, 128])] {
            let mut preview = Vec::new();
            let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut preview, 100);
            encoder.set_icc_profile(profile).unwrap();
            encoder.encode_image(&img).unwrap();
            let mut file = tiff_naming(6, 512, preview.len() as u32);
            file.resize(512, 0);
            file.extend_from_slice(&preview);
            let p = temp("profile.nef", &file);
            let b = thumbnail(&p, 200).unwrap();
            assert_eq!((b.width, b.height), (100, 200));
            assert!(b.data[..3].iter().zip(expected).all(|(v, e)| v.abs_diff(e) <= 5), "{:?}", &b.data[..4]);
            assert_eq!(b.data[3], 255);
            let _ = std::fs::remove_dir_all(p.parent().unwrap());
        }
    }
}
