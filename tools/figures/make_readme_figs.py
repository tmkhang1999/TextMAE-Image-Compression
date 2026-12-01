"""Build the dark, animated README figures (output: assets/figures/readme/).

Same style as the animated figures in the other repos of the author. The light method diagrams
are recoloured, so labels and thumbnails stay the same, and a motion layer is added on top
(CSS keyframes and SMIL only, so it plays inside a GitHub <img>).

Usage, from the repo root:  python tools/figures/make_readme_figs.py
"""
import base64
import io
import math
import os
import re
import sys

FONT = 'Outfit, &quot;Segoe UI&quot;, system-ui, -apple-system, Roboto, Helvetica, Arial, sans-serif'
CYAN = '#38bdf8'
IDLE_STROKE = 'rgba(255,255,255,0.25)'
NODE_FILL = '#131c36'
NODE_FILL_ON = '#0c2a42'


def f(v):
    """Short number formatting for SVG attributes."""
    v = round(v, 2)
    return str(int(v)) if v == int(v) else ('%g' % v)


def esc(s):
    return s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


class Anim:
    """Collects per-element keyframes on one shared loop of L seconds."""

    def __init__(self, loop):
        self.L = loop
        self.css = []
        self.final = []
        self.n = 0

    def _name(self):
        self.n += 1
        return 'k%d' % self.n

    def keyframes(self, frames, final):
        """frames: list of (time_s, {prop: value}). Returns a class name to put on the element."""
        name = self._name()
        frames = sorted(frames, key=lambda fr: fr[0])
        if frames[0][0] > 0:
            frames.insert(0, (0, frames[0][1]))
        if frames[-1][0] < self.L:
            frames.append((self.L, frames[-1][1]))
        body = []
        for t, props in frames:
            if t < 0 or t > self.L:
                raise ValueError('keyframe time %.2f outside loop %.2f' % (t, self.L))
            pct = '%.2f%%' % (100.0 * t / self.L)
            body.append('%s{%s}' % (pct, ';'.join('%s:%s' % kv for kv in props.items())))
        self.css.append('@keyframes %s{%s}' % (name, ''.join(body)))
        self.css.append('.%s{animation:%s %ss linear infinite}' % (name, name, f(self.L)))
        self.final.append('.%s{%s}' % (name, ';'.join('%s:%s' % kv for kv in final.items())))
        return name

    def hold_end(self):
        """Everything lit holds until this time, then fades back to idle before the loop restarts."""
        return self.L - 0.8, self.L - 0.25

    def light(self, t, idle, on):
        """Switch from idle to on at time t (0.2 s ramp), hold, reset at the loop end."""
        h0, h1 = self.hold_end()
        return self.keyframes([(0, idle), (t, idle), (t + 0.2, on), (h0, on), (h1, idle)], on)

    def draw(self, t0, t1):
        """Draw a path in between t0 and t1 (path uses pathLength=100)."""
        h0, h1 = self.hold_end()
        return self.keyframes([
            (0, {'stroke-dashoffset': '100', 'opacity': '1'}),
            (t0, {'stroke-dashoffset': '100', 'opacity': '1'}),
            (t1, {'stroke-dashoffset': '0', 'opacity': '1'}),
            (h0, {'stroke-dashoffset': '0', 'opacity': '1'}),
            (h1, {'stroke-dashoffset': '0', 'opacity': '0'}),
            (h1 + 0.01, {'stroke-dashoffset': '100', 'opacity': '0'}),
        ], {'stroke-dashoffset': '0', 'opacity': '1'})

    def dot(self, d, t0, t1, r=5):
        """A dot that travels path d between t0 and t1 (SMIL, so it plays inside <img>)."""
        a, b = t0 / self.L, t1 / self.L
        if not (0 < a < b < 1):
            raise ValueError('dot window %.2f-%.2f outside loop %.2f' % (t0, t1, self.L))
        L = f(self.L)
        return ('<circle class="dot" r="%s" fill="%s">'
                '<animateMotion path="%s" dur="%ss" repeatCount="indefinite" calcMode="linear" '
                'keyPoints="0;0;1;1" keyTimes="0;%.4f;%.4f;1"/>'
                '<animate attributeName="opacity" values="0;1;0" keyTimes="0;%.4f;%.4f" '
                'dur="%ss" calcMode="discrete" repeatCount="indefinite"/></circle>'
                % (r, CYAN, d, L, a, b, a, b, L))

    def style(self):
        return ('\n'.join(self.css) + '\n@media (prefers-reduced-motion: reduce){'
                '*{animation:none !important}.dot{display:none}' + ''.join(
                    s.replace('{', '{', 1).replace('}', ' !important}').replace(';', ' !important;')
                    for s in self.final) + '}')


BASE_CSS = (
    'text{font-family:%s}'
    '.t16{font-size:16px;font-weight:400;fill:#f1f5f9}'
    '.b16{font-size:16px;font-weight:700;fill:#f1f5f9}'
    '.n16{font-size:16px;font-weight:400;fill:#cbd5e1}'
    '.m13{font-size:13px;font-weight:400;fill:#94a3b8}'
    '.box{fill:%s;stroke:%s;stroke-width:1.5}'
    '.dash{stroke-dasharray:6 5}'
    '.edge{fill:none;stroke:%s;stroke-width:1.5}'
    '.lit{fill:none;stroke:%s;stroke-width:2;stroke-dasharray:100 101;stroke-dashoffset:100}'
    '.ink{fill:none;stroke:#cbd5e1;stroke-width:1.5;stroke-linecap:round;stroke-linejoin:round}'
) % (FONT, NODE_FILL, IDLE_STROKE, IDLE_STROKE, CYAN)

NODE_IDLE = {'fill': NODE_FILL, 'stroke': IDLE_STROKE}
NODE_ON = {'fill': NODE_FILL_ON, 'stroke': CYAN}


def card(w, h):
    return ('<defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">'
            '<stop offset="0" stop-color="#0f172a"/><stop offset="1" stop-color="#1e1b4b"/></linearGradient>'
            '<marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="9" markerHeight="9" '
            'markerUnits="userSpaceOnUse" orient="auto"><path d="M1 1 L9 5 L1 9" fill="none" '
            'stroke="rgba(255,255,255,0.45)" stroke-width="1.5"/></marker></defs>'
            '<rect x="0.5" y="0.5" width="%s" height="%s" rx="16" fill="url(#bg)" '
            'stroke="rgba(255,255,255,0.08)" stroke-width="1"/>' % (f(w - 1), f(h - 1)))


def svg_doc(w, h, title, desc, anim, body):
    out = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" width="%d" height="%d" '
           'role="img" aria-labelledby="ttl dsc">\n<title id="ttl">%s</title>\n<desc id="dsc">%s</desc>\n'
           '<style>\n%s\n%s\n</style>\n%s\n%s\n</svg>\n'
           % (w, h, w, h, esc(title), esc(desc), BASE_CSS, anim.style(), card(w, h), '\n'.join(body)))
    # README files must stay plain ASCII (Khang's rule); fail loudly instead of writing junk.
    try:
        out.encode('ascii')
    except UnicodeEncodeError as e:
        raise SystemExit('non-ASCII character in output: %s' % e)
    return out


def text(x, y, s, cls, anchor='start', extra=''):
    return '<text x="%s" y="%s" class="%s" text-anchor="%s"%s>%s</text>' % (f(x), f(y), cls, anchor, extra, esc(s))


def write(path, content):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='ascii', newline='\n') as fh:
        fh.write(content)
    size = os.path.getsize(path)
    print('%s  %d bytes' % (path, size))


# light palette of make_diagrams.py -> dark palette of the portfolio
PALETTE = {
    '#ffffff': NODE_FILL,        # cards, quantizer boxes, the "+" node
    '#172033': '#f1f5f9',        # titles
    '#475467': '#94a3b8',        # arrows and secondary text
    '#d9e0e8': IDLE_STROKE,      # thumbnail frames
    '#1677ff': CYAN,             # learned stream
    '#eaf3ff': NODE_FILL_ON,
    '#d3e4ff': '#1e2a5c',        # TextMAE LIC fill (kept distinct from MAE)
    '#0b4fbf': '#a5b4fc',        # TextMAE LIC stroke
    '#b9d6ff': '#2d5f8f',        # shaded context slices
    '#b7791f': '#fbbf24',        # JPEG / entropy-coded stream
    '#f6e3bd': '#3b2c0e',
}
HEX = re.compile(r'(?<![&\w])#[0-9a-fA-F]{6}\b')


def restyle(svg):
    """Recolour a light diagram and swap its white background for the dark card."""
    m = re.search(r'viewBox="([\d.\s-]+)"', svg)
    if not m:
        raise SystemExit('restyle: no viewBox found')
    vx, vy, vw, vh = [float(v) for v in m.group(1).split()]
    bg = re.search(r'<rect (?:x="0" y="0" |y="%s" )?width="%s" height="[\d.]+" fill="#ffffff"/>'
                   % (f(vy), f(vw)), svg)
    if not bg:
        raise SystemExit('restyle: background rect not found')
    cardsvg = card(vw, vh)
    if vx or vy:
        cardsvg = '<g transform="translate(%s %s)">%s</g>' % (f(vx), f(vy), cardsvg)
    svg = svg[:bg.start()] + '@@CARD@@' + svg[bg.end():]

    unknown = set()

    def sub(mo):
        c = mo.group(0).lower()
        if c not in PALETTE:
            unknown.add(c)
            return c
        return PALETTE[c]
    svg = HEX.sub(sub, svg)
    if unknown:
        raise SystemExit('restyle: colours without a dark mapping: %s' % sorted(unknown))
    return svg.replace('@@CARD@@', cardsvg)


def add_motion(svg, plan, loop, desc_note=None):
    """plan: list of (kind, key, t0[, t1]).
    kind 'edge': key = start of a path d; the edge lights and a dot runs it between t0 and t1.
    kind 'node': key = regex of a <rect ...> or <circle ...> start tag; its stroke turns cyan at t0.
    kind 'image': key = regex of an <image ...> or <use ...> tag; it brightens from dim at t0."""
    A = Anim(loop)
    over = []
    for step in plan:
        kind, key, t0 = step[:3]
        if kind == 'edge':
            m = re.search(r'<path d="(%s[^"]*)"' % re.escape(key), svg)
            if not m:
                raise SystemExit('motion: edge %r not found' % key)
            d = m.group(1)
            over.append('<path d="%s" pathLength="100" class="lit %s"/>' % (d, A.draw(t0, step[3])))
            over.append(A.dot(d, t0, step[3]))
            continue
        hits = list(re.finditer(key, svg))
        if len(hits) != 1:
            raise SystemExit('motion: %s %r matched %d times' % (kind, key, len(hits)))
        tag = hits[0]
        if kind == 'node':
            stroke = re.search(r'stroke="([^"]+)"', tag.group(0)).group(1)
            cls = A.light(t0, {'stroke': stroke}, {'stroke': CYAN})
        elif kind == 'image':
            # A dark veil over the thumbnail fades out (opacity on <image> itself did not
            # repaint reliably in Chrome's headless render, a veil rect does).
            s = tag.group(0)
            g = re.search(r'translate\(([\d.]+),([\d.]+)\) scale\(([\d.]+)\)', s)
            if g:
                x, y, w = [float(v) for v in g.groups()]
                h = w
            else:
                x, y, w, h = [float(re.search(r'\b%s="([\d.]+)"' % a, s).group(1))
                              for a in ('x', 'y', 'width', 'height')]
            veil = A.light(t0, {'opacity': '0.7'}, {'opacity': '0'})
            new = s + '<rect x="%s" y="%s" width="%s" height="%s" fill="%s" class="%s"/>' % (
                f(x), f(y), f(w), f(h), NODE_FILL, veil)
            svg = svg[:tag.start()] + new + svg[tag.end():]
            continue
        else:
            raise SystemExit('motion: unknown kind %s' % kind)
        s = tag.group(0)
        new = s.replace(' ', ' class="%s" ' % cls, 1)
        svg = svg[:tag.start()] + new + svg[tag.end():]
    style = '<style>\n.lit{fill:none;stroke:%s;stroke-width:2.2;stroke-dasharray:100 101;stroke-dashoffset:100}\n%s\n</style>' % (CYAN, A.style())
    svg = re.sub(r'(<svg[^>]*>)', r'\1\n' + style.replace('\\', r'\\'), svg, count=1)
    return svg.replace('</svg>', '\n'.join(over) + '\n</svg>')


def ascii_check(svg, name):
    try:
        svg.encode('ascii')
    except UnicodeEncodeError as e:
        raise SystemExit('%s: non-ASCII character: %s' % (name, e))
    return svg


# ---------------------------------------------------------------- TextMAE
def textmae(repo):
    fig = os.path.join(repo, 'assets', 'figures')
    out = os.path.join(fig, 'readme')
    codec = restyle(open(os.path.join(fig, 'codec.svg')).read())
    write(os.path.join(out, 'codec-dark.svg'), ascii_check(codec, 'textmae codec'))

    ov = restyle(open(os.path.join(fig, 'overview.svg')).read())
    ov = ov.replace('<text x="663" y="159"', '<text x="663" y="156"')
    plan = [
        ('image', r'<use href="#img-input"[^>]*>', 0.3),
        ('edge', 'M126 170 H164', 0.5, 0.9),
        ('node', r'<rect x="168" y="130"[^>]*>', 0.9),
        ('edge', 'M306 170 H340', 1.1, 1.5),
        ('image', r'<use href="#img-kept"[^>]*>', 1.5),
        ('edge', 'M446 170 H492', 1.7, 2.1),
        ('node', r'<rect x="504" y="132"[^>]*>', 2.1),
        ('edge', 'M564 176 V188', 2.3, 2.5),
        ('node', r'<rect x="504" y="188"[^>]*>', 2.5),
        ('edge', 'M636 170 H690', 2.7, 3.1),
        ('image', r'<use href="#img-decoded"[^>]*>', 3.1),
        ('edge', 'M126 192 C150', 3.3, 3.8),
        ('node', r'<rect x="168" y="300"[^>]*>', 3.8),
        ('edge', 'M306 340 H350', 4.0, 4.4),
        ('node', r'<rect x="352" y="316"[^>]*>', 4.4),
        ('edge', 'M720 340 H880 V212', 4.6, 5.3),
        ('edge', 'M798 170 H828', 4.9, 5.3),
        ('node', r'<rect x="830" y="130"[^>]*>', 5.3),
        ('edge', 'M932 170 H960', 5.5, 5.9),
        ('image', r'<use href="#img-refined"[^>]*>', 5.9),
    ]
    ov = add_motion(ov, plan, 8.5)
    write(os.path.join(out, 'overview-anim.svg'), ascii_check(ov, 'textmae overview'))


if __name__ == '__main__':
    textmae(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
