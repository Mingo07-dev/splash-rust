//! Who may ask: the key, and the names a request may call the server by.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! server/http_security.py and server/origins.py (Apache-2.0; see NOTICE).
//! Changes: no `--allowed-origin`, so only the server's own pages have an
//! Origin that is served.

use std::net::IpAddr;

use crate::error::ApiError;
use crate::http::Head;

/// The names that always reach this machine.
const LOOPBACK_NAMES: [&str; 3] = ["localhost", "127.0.0.1", "::1"];
/// The most of a refused header a message repeats.
const MOST_ECHOED: usize = 256;

pub(crate) struct Access {
    api_key: Option<String>,
    /// In lower case, without brackets or a final dot.
    hosts: Vec<String>,
}

impl Access {
    pub fn new(bind_host: &str, allowed_hosts: &[String], api_key: Option<String>) -> Self {
        // A wildcard address is what is listened on, not what anyone asks for.
        let bound = Some(bind_host).filter(|&host| host != "0.0.0.0" && host != "::");
        let hosts = allowed_hosts
            .iter()
            .map(String::as_str)
            .chain(bound)
            .chain(LOOPBACK_NAMES)
            .map(normal_host)
            .collect();
        Self { api_key, hosts }
    }

    /// Refuses a request the server must not answer. `local` is the address
    /// the connection arrived at; `keyed` whether the path needs the key.
    pub fn check(&self, head: &Head, local: IpAddr, keyed: bool) -> Result<(), ApiError> {
        self.check_origin(head, local)?;
        match &self.api_key {
            Some(key) if keyed => authenticate(head, key),
            _ => Ok(()),
        }
    }

    /// Exactly one Host the server is known by, which keeps DNS-rebound pages
    /// out, and no Origin but its own.
    fn check_origin(&self, head: &Head, local: IpAddr) -> Result<(), ApiError> {
        let hosts: Vec<&str> = head.header_values("host").collect();
        let origins: Vec<&str> = head.header_values("origin").collect();
        let (&[host], 0 | 1) = (hosts.as_slice(), origins.len()) else {
            return Err(forbidden(
                "expected one Host header and at most one Origin header".to_owned(),
            ));
        };
        let (host, port) =
            parse_authority(host).ok_or_else(|| forbidden("invalid Host header".to_owned()))?;
        if !self.hosts.contains(&host) && host != local.to_canonical().to_string() {
            return Err(forbidden(format!("Host {} is not allowed", shown(&host))));
        }
        let Some(&origin) = origins.first() else {
            return Ok(());
        };
        let (default_port, origin_host, origin_port) =
            parse_origin(origin).ok_or_else(|| forbidden("invalid Origin header".to_owned()))?;
        let own = origin_host == host
            && origin_port.unwrap_or(default_port) == port.unwrap_or(default_port);
        if !own {
            return Err(forbidden(format!(
                "Origin {} is not allowed",
                shown(origin)
            )));
        }
        Ok(())
    }
}

fn forbidden(message: String) -> ApiError {
    ApiError::new(403, "forbidden", message)
}

fn shown(value: &str) -> &str {
    value
        .char_indices()
        .nth(MOST_ECHOED)
        .map_or(value, |(end, _)| &value[..end])
}

fn normal_host(host: &str) -> String {
    let host = host.trim_start_matches('[').trim_end_matches(']');
    host.trim_end_matches('.').to_ascii_lowercase()
}

/// `host`, `host:port` or `[v6]:port` in visible ASCII, with nothing else.
fn parse_authority(value: &str) -> Option<(String, Option<u16>)> {
    if !value.bytes().all(|b| b.is_ascii_graphic()) || value.contains(['@', '/', '?', '#']) {
        return None;
    }
    let (host, port) = match value.strip_prefix('[') {
        Some(rest) => {
            let (host, after) = rest.split_once(']')?;
            let port = match after {
                "" => "",
                after => after.strip_prefix(':')?,
            };
            (host, port)
        }
        None => value.split_once(':').unwrap_or((value, "")),
    };
    let port = match port {
        "" => None,
        digits => Some(digits.parse().ok()?),
    };
    let host = normal_host(host);
    (!host.is_empty()).then_some((host, port))
}

/// The default port of an origin's scheme, its host and the port it names.
fn parse_origin(value: &str) -> Option<(u16, String, Option<u16>)> {
    let (scheme, authority) = value.split_once("://")?;
    let default_port = match scheme.to_ascii_lowercase().as_str() {
        "http" => 80,
        "https" => 443,
        _ => return None,
    };
    let (host, port) = parse_authority(authority)?;
    Some((default_port, host, port))
}

/// Every credential given must be the key, each header only once: some SDKs
/// send both.
fn authenticate(head: &Head, key: &str) -> Result<(), ApiError> {
    let bearers: Vec<Option<&str>> = head
        .header_values("authorization")
        .map(|value| {
            let (scheme, token) = value.split_once(' ')?;
            scheme.eq_ignore_ascii_case("bearer").then_some(token)
        })
        .collect();
    let api_keys: Vec<Option<&str>> = head.header_values("x-api-key").map(Some).collect();
    let given = bearers.len() + api_keys.len() > 0;
    let once = bearers.len() <= 1 && api_keys.len() <= 1;
    let all_match = bearers
        .iter()
        .chain(&api_keys)
        .all(|value| value.is_some_and(|value| same_secret(value, key)));
    if given && once && all_match {
        return Ok(());
    }
    Err(ApiError::new(
        401,
        "authentication_error",
        "invalid or missing API key",
    ))
}

/// Compares in a time that depends on the lengths only.
fn same_secret(given: &str, key: &str) -> bool {
    let difference = given
        .bytes()
        .zip(key.bytes())
        .fold(0, |bits, (a, b)| bits | (a ^ b));
    std::hint::black_box(difference) == 0 && given.len() == key.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::RequestReader;
    use std::io::Cursor;
    use std::net::Ipv4Addr;

    const LOCAL: IpAddr = IpAddr::V4(Ipv4Addr::new(192, 168, 1, 7));

    fn head(lines: &str) -> Head {
        let text = format!("GET / HTTP/1.1\r\n{lines}\r\n");
        RequestReader::new(Cursor::new(text.into_bytes()))
            .head()
            .unwrap()
    }

    fn status(access: &Access, lines: &str, keyed: bool) -> u16 {
        access
            .check(&head(lines), LOCAL, keyed)
            .map_or_else(|error| error.status, |()| 200)
    }

    #[test]
    fn hosts_and_origins_must_be_the_servers_own() {
        let access = Access::new("127.0.0.1", &["Proxy.Example".to_owned()], None);
        for (lines, want) in [
            ("Host: 127.0.0.1:8080\r\n", 200),
            ("Host: LocalHost.\r\n", 200),
            ("Host: [::1]:9\r\n", 200),
            ("Host: proxy.example\r\n", 200),
            ("Host: 192.168.1.7:8080\r\n", 200),
            ("", 403),
            ("Host: localhost\r\nHost: localhost\r\n", 403),
            ("Host: attacker.test\r\n", 403),
            ("Host: \r\n", 403),
            ("Host: user@localhost\r\n", 403),
            ("Host: localhost/x\r\n", 403),
            ("Host: localhost:x\r\n", 403),
            ("Host: localhost:70000\r\n", 403),
            ("Host: local host\r\n", 403),
            ("Host: ::1\r\n", 403),
            ("Host: localhost:80\r\nOrigin: http://localhost\r\n", 200),
            ("Host: localhost\r\nOrigin: https://LOCALHOST:443\r\n", 200),
            (
                "Host: localhost:8080\r\nOrigin: http://localhost:8080\r\n",
                200,
            ),
            (
                "Host: localhost:8080\r\nOrigin: http://localhost:8081\r\n",
                403,
            ),
            (
                "Host: localhost:8080\r\nOrigin: http://127.0.0.1:8080\r\n",
                403,
            ),
            ("Host: localhost\r\nOrigin: http://attacker.test\r\n", 403),
            ("Host: localhost\r\nOrigin: http://localhost/\r\n", 403),
            ("Host: localhost\r\nOrigin: null\r\n", 403),
            ("Host: localhost\r\nOrigin: tauri://localhost\r\n", 403),
            (
                "Host: localhost\r\nOrigin: http://localhost\r\nOrigin: http://localhost\r\n",
                403,
            ),
        ] {
            assert_eq!(status(&access, lines, true), want, "{lines:?}");
        }
    }

    #[test]
    fn a_wildcard_bind_is_no_name_of_the_server() {
        let access = Access::new("0.0.0.0", &[], None);
        assert_eq!(status(&access, "Host: 0.0.0.0\r\n", true), 403);
        assert_eq!(status(&access, "Host: 192.168.1.7\r\n", true), 200);
        let named = Access::new("studio.local", &[], None);
        assert_eq!(status(&named, "Host: studio.local:1\r\n", true), 200);
    }

    #[test]
    fn every_key_given_must_be_the_key() {
        let access = Access::new("127.0.0.1", &[], Some("secret".to_owned()));
        for (lines, want) in [
            ("", 401),
            ("Authorization: Bearer secret\r\n", 200),
            ("Authorization: bEaReR secret\r\n", 200),
            ("x-api-key: secret\r\n", 200),
            ("Authorization: Bearer secret\r\nx-api-key: secret\r\n", 200),
            ("Authorization: Bearer wrong\r\n", 401),
            ("Authorization: Bearer secre\r\n", 401),
            ("Authorization: Basic secret\r\n", 401),
            ("Authorization: secret\r\n", 401),
            ("Authorization: Bearer secret\r\nx-api-key: wrong\r\n", 401),
            ("x-api-key: secret\r\nx-api-key: secret\r\n", 401),
            (
                "Authorization: Bearer secret\r\nAuthorization: Bearer secret\r\n",
                401,
            ),
        ] {
            let lines = format!("Host: localhost\r\n{lines}");
            assert_eq!(status(&access, &lines, true), want, "{lines:?}");
        }
    }

    #[test]
    fn a_public_path_needs_no_key_but_a_served_host() {
        let access = Access::new("127.0.0.1", &[], Some("secret".to_owned()));
        assert_eq!(status(&access, "Host: localhost\r\n", false), 200);
        assert_eq!(status(&access, "Host: attacker.test\r\n", false), 403);
    }
}
