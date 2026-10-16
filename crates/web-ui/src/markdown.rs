use pulldown_cmark::{CodeBlockKind, Event, HeadingLevel, Options, Parser, Tag, TagEnd};
use yew::prelude::*;

#[derive(Clone, Debug, PartialEq)]
enum Node {
    Text(String),
    Element {
        tag: &'static str,
        class: Option<String>,
        href: Option<String>,
        children: Vec<Node>,
    },
    Code {
        language: String,
        source: String,
    },
}

impl Node {
    fn text(&self, out: &mut String) {
        match self {
            Self::Text(value) => out.push_str(value),
            Self::Element { children, .. } => children.iter().for_each(|node| node.text(out)),
            Self::Code { source, .. } => out.push_str(source),
        }
    }

    fn render(&self) -> Html {
        match self {
            Self::Text(value) => html! { {value.clone()} },
            Self::Code { language, source } => html! {
                <CodeBlock language={language.clone()} source={source.clone()} />
            },
            Self::Element {
                tag,
                class,
                href,
                children,
            } => {
                let children = children.iter().map(Node::render).collect::<Html>();
                match *tag {
                    "p" => html! { <p class={class.clone()}>{children}</p> },
                    "h1" => html! { <h1 class={class.clone()}>{children}</h1> },
                    "h2" => html! { <h2 class={class.clone()}>{children}</h2> },
                    "h3" => html! { <h3 class={class.clone()}>{children}</h3> },
                    "h4" => html! { <h4 class={class.clone()}>{children}</h4> },
                    "h5" => html! { <h5 class={class.clone()}>{children}</h5> },
                    "h6" => html! { <h6 class={class.clone()}>{children}</h6> },
                    "em" => html! { <em>{children}</em> },
                    "strong" => html! { <strong>{children}</strong> },
                    "del" => html! { <del>{children}</del> },
                    "blockquote" => html! { <blockquote>{children}</blockquote> },
                    "ul" => html! { <ul>{children}</ul> },
                    "ol" => html! { <ol>{children}</ol> },
                    "li" => html! { <li>{children}</li> },
                    "hr" => html! { <hr /> },
                    "br" => html! { <br /> },
                    "pre" => html! { <pre>{children}</pre> },
                    "table" => html! { <table>{children}</table> },
                    "thead" => html! { <thead>{children}</thead> },
                    "tbody" => html! { <tbody>{children}</tbody> },
                    "tr" => html! { <tr>{children}</tr> },
                    "th" => html! { <th>{children}</th> },
                    "td" => html! { <td>{children}</td> },
                    "a" => {
                        if let Some(href) = href {
                            html! { <a href={href.clone()} target="_blank" rel="noopener noreferrer">{children}</a> }
                        } else {
                            html! { <span class="unsafe-link">{children}</span> }
                        }
                    }
                    "code" => html! { <code>{children}</code> },
                    "span" => html! { <span>{children}</span> },
                    _ => html! { <span>{children}</span> },
                }
            }
        }
    }
}

fn element(tag: &'static str) -> Node {
    Node::Element {
        tag,
        class: None,
        href: None,
        children: Vec::new(),
    }
}

fn push(stack: &mut [Node], node: Node) {
    if let Some(Node::Element { children, .. }) = stack.last_mut() {
        children.push(node);
    }
}

fn heading(level: HeadingLevel) -> &'static str {
    match level {
        HeadingLevel::H1 => "h1",
        HeadingLevel::H2 => "h2",
        HeadingLevel::H3 => "h3",
        HeadingLevel::H4 => "h4",
        HeadingLevel::H5 => "h5",
        HeadingLevel::H6 => "h6",
    }
}

fn open_tag(tag: Tag<'_>) -> Node {
    match tag {
        Tag::Paragraph => element("p"),
        Tag::Heading { level, .. } => element(heading(level)),
        Tag::BlockQuote(_) => element("blockquote"),
        Tag::List(Some(_)) => element("ol"),
        Tag::List(None) => element("ul"),
        Tag::Item => element("li"),
        Tag::Emphasis => element("em"),
        Tag::Strong => element("strong"),
        Tag::Strikethrough => element("del"),
        Tag::Link { dest_url, .. } => {
            let href = safe_href(&dest_url).map(str::to_owned);
            Node::Element {
                tag: "a",
                class: None,
                href,
                children: Vec::new(),
            }
        }
        Tag::Image { .. } => element("span"),
        Tag::Table(_) => element("table"),
        Tag::TableHead => element("thead"),
        Tag::TableRow => element("tr"),
        Tag::TableCell => element("td"),
        Tag::CodeBlock(_) => element("pre"),
        _ => element("span"),
    }
}

fn end_tag(tag: TagEnd) -> &'static str {
    match tag {
        TagEnd::Paragraph => "p",
        TagEnd::Heading(level) => heading(level),
        TagEnd::BlockQuote(_) => "blockquote",
        TagEnd::List(true) => "ol",
        TagEnd::List(false) => "ul",
        TagEnd::Item => "li",
        TagEnd::Emphasis => "em",
        TagEnd::Strong => "strong",
        TagEnd::Strikethrough => "del",
        TagEnd::Link => "a",
        TagEnd::Image => "span",
        TagEnd::Table => "table",
        TagEnd::TableHead => "thead",
        TagEnd::TableRow => "tr",
        TagEnd::TableCell => "td",
        TagEnd::CodeBlock => "pre",
        _ => "span",
    }
}

fn safe_href(url: &str) -> Option<&str> {
    let trimmed = url.trim();
    let scheme_end = trimmed.find(':')?;
    let scheme = trimmed[..scheme_end].to_ascii_lowercase();
    match scheme.as_str() {
        "http" | "https" | "mailto" => Some(trimmed),
        _ => None,
    }
}

fn parse(source: &str) -> Vec<Node> {
    let options =
        Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH | Options::ENABLE_TASKLISTS;
    let mut stack = vec![element("div")];
    let mut code: Option<(String, String)> = None;
    for event in Parser::new_ext(source, options) {
        match event {
            Event::Start(Tag::CodeBlock(kind)) => {
                let language = match kind {
                    CodeBlockKind::Fenced(info) => {
                        info.split_whitespace().next().unwrap_or("").to_owned()
                    }
                    CodeBlockKind::Indented => String::new(),
                };
                code = Some((language, String::new()));
            }
            Event::End(TagEnd::CodeBlock) => {
                if let Some((language, source)) = code.take() {
                    push(&mut stack, Node::Code { language, source });
                }
            }
            Event::Text(text) if code.is_some() => {
                if let Some((_, source)) = code.as_mut() {
                    source.push_str(&text);
                }
            }
            Event::Start(Tag::TableCell) => {
                let in_header = stack
                    .iter()
                    .any(|node| matches!(node, Node::Element { tag: "thead", .. }));
                stack.push(element(if in_header { "th" } else { "td" }));
            }
            Event::Start(tag) => stack.push(open_tag(tag)),
            Event::End(tag) => {
                let wanted = end_tag(tag);
                if stack.len() > 1 {
                    let node = stack.pop().expect("non-root stack");
                    if let Node::Element { tag, .. } = &node {
                        if *tag == wanted {
                            push(&mut stack, node);
                        } else {
                            push(&mut stack, node);
                        }
                    }
                }
            }
            Event::Text(text) | Event::Code(text) | Event::Html(text) | Event::InlineHtml(text) => {
                push(&mut stack, Node::Text(text.into_string()));
            }
            Event::SoftBreak => push(&mut stack, Node::Text(" ".into())),
            Event::HardBreak => push(&mut stack, element("br")),
            Event::Rule => push(&mut stack, element("hr")),
            Event::TaskListMarker(checked) => {
                push(
                    &mut stack,
                    Node::Text(if checked {
                        "☑ ".into()
                    } else {
                        "☐ ".into()
                    }),
                );
            }
            Event::InlineMath(value)
            | Event::DisplayMath(value)
            | Event::FootnoteReference(value) => {
                push(&mut stack, Node::Text(value.into_string()));
            }
        }
    }
    if let Some((language, source)) = code.take() {
        push(&mut stack, Node::Code { language, source });
    }
    match stack.into_iter().next() {
        Some(Node::Element { children, .. }) => children,
        _ => Vec::new(),
    }
}

fn supported_language(language: &str) -> Option<&'static str> {
    match language.to_ascii_lowercase().as_str() {
        "rs" | "rust" => Some("rust"),
        "sh" | "bash" | "shell" | "zsh" => Some("shell"),
        "json" => Some("json"),
        "js" | "javascript" | "ts" | "typescript" => Some("javascript"),
        "py" | "python" => Some("python"),
        "html" | "xml" => Some("html"),
        "css" => Some("css"),
        "sql" => Some("sql"),
        "c" | "h" | "cpp" | "c++" => Some("c"),
        _ => None,
    }
}

fn highlight_token(token: &str, language: &str) -> Option<&'static str> {
    if token.starts_with(['"', '\'', '`']) {
        return Some("tok-string");
    }
    if token.starts_with(['#', '/', '-']) {
        return None;
    }
    if token.chars().next().is_some_and(|ch| ch.is_ascii_digit()) {
        return Some("tok-number");
    }
    let keywords = match language {
        "rust" => {
            "fn let mut pub use mod struct enum impl trait match if else for in while loop return async await move self Self crate const static type where as impl dyn ref true false"
        }
        "javascript" => {
            "const let var function return async await class new this if else for of in while try catch throw import export from default true false null undefined"
        }
        "python" => {
            "def class return async await if elif else for in while try except raise import from as with lambda yield pass break continue True False None"
        }
        "shell" => "if then else fi for in do done case esac function export local return",
        "c" => {
            "void int char float double long short unsigned signed struct enum typedef const static return if else for while do switch case break continue"
        }
        "sql" => {
            "select from where join left right inner outer on as insert into values update set delete create table group by order limit"
        }
        _ => "true false null",
    };
    if keywords.split_whitespace().any(|keyword| keyword == token) {
        Some("tok-keyword")
    } else {
        None
    }
}

fn highlighted_segments(source: &str, language: &str) -> Vec<(Option<&'static str>, String)> {
    let mut result = Vec::new();
    let mut start = 0;
    let mut current = None::<&str>;
    for (index, ch) in source
        .char_indices()
        .chain(std::iter::once((source.len(), '\0')))
    {
        let category =
            if ch == '\0' || ch.is_whitespace() || "(){}[],:;.=<>!+-*/%&|^~?".contains(ch) {
                None
            } else {
                let tail = &source[index..];
                let end = tail.find(char::is_whitespace).unwrap_or(tail.len());
                highlight_token(&tail[..end], language)
            };
        if index > start && category != current {
            result.push((current, source[start..index].to_owned()));
            start = index;
        }
        current = category;
    }
    if start < source.len() {
        result.push((current, source[start..].to_owned()));
    }
    result
}

fn highlighted(source: &str, language: &str) -> Html {
    highlighted_segments(source, language)
        .into_iter()
        .map(|(class, text)| {
            if let Some(class) = class {
                html! { <span class={class}>{text}</span> }
            } else {
                html! { {text} }
            }
        })
        .collect()
}

#[derive(Properties, PartialEq)]
struct CodeBlockProps {
    language: String,
    source: String,
}

#[function_component(CodeBlock)]
fn code_block(props: &CodeBlockProps) -> Html {
    let copy_result = use_state(|| None::<bool>);
    let source = props.source.clone();
    let copy_state = copy_result.clone();
    let on_copy = Callback::from(move |_| {
        let text = source.clone();
        let copy_state = copy_state.clone();
        wasm_bindgen_futures::spawn_local(async move {
            let result = if let Some(window) = web_sys::window() {
                wasm_bindgen_futures::JsFuture::from(
                    window.navigator().clipboard().write_text(&text),
                )
                .await
                .is_ok()
            } else {
                false
            };
            copy_state.set(Some(result));
        });
    });
    let language = supported_language(&props.language);
    let content = if let Some(language) = language {
        highlighted(&props.source, language)
    } else {
        html! { {props.source.clone()} }
    };
    html! {
        <section class="code-block">
            <div class="code-header">
                <span>{language.unwrap_or(if props.language.is_empty() { "code" } else { &props.language })}</span>
                <div>
                    <button class="copy-code" onclick={on_copy}>{if *copy_result == Some(true) { "Copied" } else { "Copy code" }}</button>
                    if *copy_result == Some(false) {
                        <span class="copy-error" role="status">{"Clipboard unavailable"}</span>
                    }
                </div>
            </div>
            <pre><code>{content}</code></pre>
        </section>
    }
}

#[derive(Properties, PartialEq)]
pub struct MarkdownProps {
    pub source: String,
}

#[function_component(Markdown)]
pub fn markdown(props: &MarkdownProps) -> Html {
    html! { <div class="markdown-body">{parse(&props.source).iter().map(Node::render).collect::<Html>()}</div> }
}

pub fn plain_text(source: &str) -> String {
    let mut text = String::new();
    parse(source).iter().for_each(|node| node.text(&mut text));
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_html_is_kept_as_text_and_never_becomes_a_markup_node() {
        let nodes = parse("<script>alert('x')</script>");
        assert_eq!(
            plain_text("<script>alert('x')</script>"),
            "<script>alert('x')</script>"
        );
        fn contains_script_element(node: &Node) -> bool {
            match node {
                Node::Element { tag, children, .. } => {
                    *tag == "script" || children.iter().any(contains_script_element)
                }
                _ => false,
            }
        }
        assert!(nodes.iter().all(|node| !contains_script_element(node)));
    }

    #[test]
    fn link_schemes_are_allowlisted_case_insensitively() {
        assert_eq!(
            safe_href("HTTPS://example.com"),
            Some("HTTPS://example.com")
        );
        assert_eq!(
            safe_href("mailto:user@example.com"),
            Some("mailto:user@example.com")
        );
        for url in [
            "javascript:alert(1)",
            "data:text/html,hi",
            "file:///etc/passwd",
            "//example.com",
        ] {
            assert_eq!(safe_href(url), None, "{url}");
        }
    }

    #[test]
    fn parsed_unsafe_links_keep_label_without_href() {
        let nodes = parse("[run](javascript:alert%281%29)");
        fn anchor_hrefs(nodes: &[Node], found: &mut Vec<Option<String>>) {
            for node in nodes {
                if let Node::Element {
                    tag,
                    href,
                    children,
                    ..
                } = node
                {
                    if *tag == "a" {
                        found.push(href.clone());
                    }
                    anchor_hrefs(children, found);
                }
            }
        }
        let mut hrefs = Vec::new();
        anchor_hrefs(&nodes, &mut hrefs);
        assert_eq!(hrefs, vec![None]);
        assert!(plain_text("[run](javascript:alert%281%29)").contains("run"));
    }

    #[test]
    fn malformed_fences_and_unicode_are_preserved() {
        let text = "before 🐢\n```rust\nfn main() {\n雪\n";
        assert_eq!(plain_text(text), "before 🐢fn main() {\n雪\n");
    }

    #[test]
    fn unknown_languages_remain_plain_text() {
        assert_eq!(supported_language("madeup"), None);
        assert_eq!(plain_text("```madeup\n<not markup>\n```"), "<not markup>\n");
    }

    #[test]
    fn configured_language_aliases_are_bounded() {
        for language in [
            "rs", "Rust", "bash", "JSON", "ts", "python", "html", "css", "sql", "cpp",
        ] {
            assert!(supported_language(language).is_some(), "{language}");
        }
        assert_eq!(supported_language("brainfuck"), None);
    }

    #[test]
    fn highlighter_classifies_common_tokens_and_leaves_unknown_code_plain() {
        assert_eq!(highlight_token("fn", "rust"), Some("tok-keyword"));
        assert_eq!(highlight_token("\"hello\"", "rust"), Some("tok-string"));
        assert_eq!(highlight_token("42", "rust"), Some("tok-number"));
        assert_eq!(highlight_token("anything", "unknown"), None);
        let source = "fn main() { println!(\"Kaplumba\"); }\n";
        let rendered: String = highlighted_segments(source, "rust")
            .into_iter()
            .map(|(_, text)| text)
            .collect();
        assert_eq!(rendered, source);
    }

    #[test]
    fn common_markdown_constructs_keep_content() {
        let source = "# hi\n\n- **one**\n- [two](https://example.com)\n\n|a|b|\n|-|-|\n|1|2|";
        let rendered = plain_text(source);
        assert!(rendered.contains("hi"));
        assert!(rendered.contains("one"));
        assert!(rendered.contains("two"));
        assert!(rendered.contains("1"));
    }
}
