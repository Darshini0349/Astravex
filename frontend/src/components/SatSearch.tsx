// Search box with autocomplete: name or NORAD ID -> /satellite/<id>.
import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router";
import { insp, KIND_ICON, type SearchItem } from "../lib/inspector";

export function SatSearch({ large = false, autoFocus = false }: { large?: boolean; autoFocus?: boolean }) {
  const [text, setText] = useState("");
  const [items, setItems] = useState<SearchItem[]>([]);
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);
  const nav = useNavigate();
  const seq = useRef(0);

  useEffect(() => {
    const t = text.trim();
    if (!t) {
      setItems([]);
      return;
    }
    const id = ++seq.current;
    const h = setTimeout(() => {
      insp.search(t, undefined, 10).then((r) => {
        if (id === seq.current) {
          setItems(r.items);
          setActive(0);
        }
      }).catch(() => id === seq.current && setItems([]));
    }, 150);
    return () => clearTimeout(h);
  }, [text]);

  const go = (it?: SearchItem) => {
    const target = it?.norad_id ?? (/^\d+$/.test(text.trim()) ? Number(text.trim()) : items[0]?.norad_id);
    if (!target) return;
    setOpen(false);
    setText("");
    nav(`/satellite/${target}`);
  };

  return (
    <div className={`sat-search relative ${large ? "w-full" : "w-full"}`}>
      <input
        type="search"
        className={`input w-full ${large ? "py-3 text-base" : "py-1.5 text-sm"}`}
        placeholder={large ? "Search by name or NORAD ID, e.g. ISS or 25544" : "Find a satellite…"}
        aria-label="Search satellites by name or NORAD ID"
        value={text}
        autoFocus={autoFocus}
        onChange={(e) => {
          setText(e.target.value);
          setOpen(true);
        }}
        onFocus={() => setOpen(true)}
        onBlur={() => setTimeout(() => setOpen(false), 150)}
        onKeyDown={(e) => {
          if (e.key === "ArrowDown") setActive((a) => Math.min(items.length - 1, a + 1));
          else if (e.key === "ArrowUp") setActive((a) => Math.max(0, a - 1));
          else if (e.key === "Enter") go(items[active]);
          else if (e.key === "Escape") setOpen(false);
        }}
      />
      {open && items.length > 0 && (
        <ul className="panel absolute inset-x-0 top-full z-50 mt-1 max-h-80 overflow-auto p-1" role="listbox">
          {items.map((it, i) => (
            <li key={it.norad_id} role="option" aria-selected={i === active}>
              <button
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => go(it)}
                className={`flex w-full items-center gap-2 rounded px-2 py-1.5 text-left text-sm ${i === active ? "bg-white/10" : "hover:bg-white/5"}`}
              >
                <span aria-hidden="true">{KIND_ICON[it.kind ?? "unknown"]}</span>
                <span className="truncate">{it.name}</span>
                <span className="tabular ml-auto shrink-0 text-xs text-ink-2">{it.norad_id} · {it.regime}</span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
