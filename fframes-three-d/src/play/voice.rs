//! Voices from a speech engine that runs on this computer.

use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::{Value, json};

use super::Line;

/// Why there is no voice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VoiceError {
    /// Nothing answers at the address: start the engine first.
    NoEngine(String),
    /// The engine does not have this voice. These are there.
    NoVoice { name: String, there: Vec<String> },
    /// The engine says this.
    Engine(String),
    /// The folder for the voices cannot be written.
    Folder(String),
}

impl std::fmt::Display for VoiceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoEngine(address) => write!(
                f,
                "no speech engine at {address}. Start AivisSpeech or VOICEVOX"
            ),
            Self::NoVoice { name, there } => {
                write!(f, "no voice {name:?}. There are: {}", there.join(", "))
            }
            Self::Engine(text) => write!(f, "the speech engine says: {text}"),
            Self::Folder(text) => write!(f, "cannot keep the voice: {text}"),
        }
    }
}

impl std::error::Error for VoiceError {}

/// A speech engine on this computer that speaks the interface of VOICEVOX, such as `AivisSpeech`. Both
/// are free, and speak Japanese with feelings.
///
/// ```rust,ignore
/// let voices = Voices::new("127.0.0.1:10101", "sound/voices");
/// let aoi = voices.find("コハク/ノーマル")?;
/// let glad = voices.find("コハク/あまあま")?;
/// let line = aoi.speed(1.05).say("お待たせしました。")?;
/// let t = play.say(role, 0.8, &line);
/// ```
///
/// Each line is made once and kept in the folder, so a film sounds the same each time, also when the
/// engine is off. When the engine knows the times of the sounds, the mouth moves by them. Otherwise it
/// listens to the voice.
#[derive(Debug, Clone)]
pub struct Voices {
    address: String,
    folder: PathBuf,
}

/// Someone who speaks, from [`Voices::find`].
#[derive(Debug, Clone)]
pub struct Voice {
    voices: Voices,
    style: i64,
    speed: f32,
    pitch: f32,
    lively: f32,
}

impl Voices {
    /// `address` is `127.0.0.1:10101` for `AivisSpeech` and `127.0.0.1:50021` for VOICEVOX.
    pub fn new(address: &str, folder: impl AsRef<Path>) -> Self {
        Self {
            address: address.to_owned(),
            folder: folder.as_ref().to_owned(),
        }
    }

    /// All voices as `name/style`, with their numbers.
    pub fn list(&self) -> Result<Vec<(String, i64)>, VoiceError> {
        let bytes = self.ask("GET", "/speakers", b"")?;
        let all: Value = serde_json::from_slice(&bytes).map_err(engine)?;
        let mut list = Vec::new();
        for who in all.as_array().into_iter().flatten() {
            let name = who["name"].as_str().unwrap_or_default();
            for style in who["styles"].as_array().into_iter().flatten() {
                if let (Some(kind), Some(id)) = (style["name"].as_str(), style["id"].as_i64()) {
                    list.push((format!("{name}/{kind}"), id));
                }
            }
        }
        Ok(list)
    }

    /// A voice by `name/style`, or by its name alone in its first style. It is remembered in the
    /// folder, so that a film can be made again without the engine.
    pub fn find(&self, name: &str) -> Result<Voice, VoiceError> {
        let file = self.folder.join("voices.json");
        let mut known: Value = std::fs::read(&file)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_else(|| json!({}));
        let id = if let Some(id) = known[name].as_i64() {
            id
        } else {
            let list = self.list()?;
            let is = |v: &&(String, i64)| v.0 == name || v.0.split('/').next() == Some(name);
            let Some((_, id)) = list.iter().find(is) else {
                return Err(VoiceError::NoVoice {
                    name: name.to_owned(),
                    there: list.into_iter().map(|v| v.0).collect(),
                });
            };
            known[name] = json!(id);
            self.keep(&file, known.to_string().as_bytes())?;
            *id
        };
        Ok(Voice {
            voices: self.clone(),
            style: id,
            speed: 1.0,
            pitch: 0.0,
            lively: 1.0,
        })
    }

    fn keep(&self, file: &Path, bytes: &[u8]) -> Result<(), VoiceError> {
        let write = || {
            std::fs::create_dir_all(&self.folder)?;
            // A file is there in full or not at all.
            let part = file.with_extension("part");
            std::fs::write(&part, bytes)?;
            std::fs::rename(&part, file)
        };
        write().map_err(|e: std::io::Error| VoiceError::Folder(e.to_string()))
    }

    /// One question to the engine over HTTP.
    fn ask(&self, method: &str, path: &str, body: &[u8]) -> Result<Vec<u8>, VoiceError> {
        let missing = |_| VoiceError::NoEngine(self.address.clone());
        let mut places = self.address.to_socket_addrs().map_err(missing)?;
        let place = places
            .next()
            .ok_or(VoiceError::NoEngine(self.address.clone()))?;
        let mut stream =
            TcpStream::connect_timeout(&place, Duration::from_secs(3)).map_err(missing)?;
        let mut answer = Vec::new();
        let mut talk = || {
            stream.set_read_timeout(Some(Duration::from_secs(300)))?;
            // HTTP 1.0: the answer comes in one piece, and ends when the engine hangs up.
            let head = format!(
                "{method} {path} HTTP/1.0\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                self.address,
                body.len()
            );
            stream.write_all(head.as_bytes())?;
            stream.write_all(body)?;
            stream.read_to_end(&mut answer)
        };
        talk().map_err(engine)?;
        let end = answer.windows(4).position(|w| w == b"\r\n\r\n");
        let end = end.ok_or_else(|| VoiceError::Engine("no HTTP answer".into()))?;
        let head = String::from_utf8_lossy(&answer[..end]).into_owned();
        let body = answer.split_off(end + 4);
        let is_good = head
            .split(' ')
            .nth(1)
            .is_some_and(|code| code.starts_with('2'));
        if is_good {
            Ok(body)
        } else {
            let text = String::from_utf8_lossy(&body);
            let text: String = text.chars().take(300).collect();
            let first = head.lines().next().unwrap_or_default();
            Err(VoiceError::Engine(format!("{first} {text}")))
        }
    }
}

fn engine(e: impl std::fmt::Display) -> VoiceError {
    VoiceError::Engine(e.to_string())
}

impl Voice {
    /// 1 is the usual speed, and 1.2 is fast.
    pub fn speed(mut self, speed: f32) -> Self {
        self.speed = speed.clamp(0.5, 2.0);
        self
    }

    /// Higher or lower, from -0.15 to 0.15.
    pub fn pitch(mut self, pitch: f32) -> Self {
        self.pitch = pitch.clamp(-0.15, 0.15);
        self
    }

    /// How much the voice goes up and down: 1 is usual, 0.5 is tired, and 1.5 is excited.
    pub fn lively(mut self, lively: f32) -> Self {
        self.lively = lively.clamp(0.0, 2.0);
        self
    }

    /// Speaks a line, or takes it from the folder when it was made before.
    pub fn say(&self, text: &str) -> Result<Line, VoiceError> {
        let numbers = [self.speed, self.pitch, self.lively];
        let key = format!("{} {numbers:?} {text}", self.style);
        // FNV-1a, which gives the same name with each compiler
        let hash = key.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        });
        let name = self.voices.folder.join(format!("{hash:016x}"));
        let (sound, plan) = (name.with_extension("wav"), name.with_extension("json"));
        let kept = std::fs::read(&sound).and_then(|w| Ok((w, std::fs::read(&plan)?)));
        let (wav, query) = if let Ok(kept) = kept {
            kept
        } else {
            let path = format!("/audio_query?speaker={}&text={}", self.style, escaped(text));
            let query = self.voices.ask("POST", &path, b"")?;
            let mut query: Value = serde_json::from_slice(&query).map_err(engine)?;
            query["speedScale"] = json!(self.speed);
            query["pitchScale"] = json!(self.pitch);
            query["intonationScale"] = json!(self.lively);
            let query = query.to_string().into_bytes();
            let path = format!("/synthesis?speaker={}", self.style);
            let wav = self.voices.ask("POST", &path, &query)?;
            self.voices.keep(&plan, &query)?;
            self.voices.keep(&sound, &wav)?;
            (wav, query)
        };
        let line = Line::from_wav(text, &wav).map_err(engine)?;
        let query: Value = serde_json::from_slice(&query).map_err(engine)?;
        let sounds = sounds(&query);
        // Some engines do not know the times before they speak. Then the mouth listens.
        let planned = sounds.last().map_or(0.0, |s| s.2);
        let is_right = (planned - line.seconds()).abs() < 0.12 * line.seconds() + 0.15;
        Ok(if is_right { line.sounds(sounds) } else { line })
    }
}

/// The sounds of a line with their start and end.
fn sounds(query: &Value) -> Vec<(String, f32, f32)> {
    let speed = query["speedScale"].as_f64().unwrap_or(1.0).max(0.1);
    let number = |v: &Value| v.as_f64().unwrap_or(0.0) / speed;
    let mut now = number(&query["prePhonemeLength"]);
    let mut all = Vec::new();
    for phrase in query["accent_phrases"].as_array().into_iter().flatten() {
        let morae = phrase["moras"].as_array().into_iter().flatten();
        for mora in morae.chain(Some(&phrase["pause_mora"]).filter(|p| p.is_object())) {
            let long = number(&mora["consonant_length"]) + number(&mora["vowel_length"]);
            let is_pause = mora["vowel"].as_str() == Some("pau");
            let text = if is_pause {
                "pau"
            } else {
                mora["text"].as_str().unwrap_or("pau")
            };
            all.push((text.to_owned(), now as f32, (now + long) as f32));
            now += long;
        }
    }
    all
}

/// A text for an address.
fn escaped(text: &str) -> String {
    use std::fmt::Write;
    let mut all = String::new();
    for b in text.bytes() {
        if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) {
            all.push(char::from(b));
        } else {
            let _ = write!(all, "%{b:02X}");
        }
    }
    all
}
