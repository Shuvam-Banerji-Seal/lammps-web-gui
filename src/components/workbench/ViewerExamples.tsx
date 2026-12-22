import React from 'react';
import { Loader2 } from 'lucide-react';
import { EXAMPLE_GROUPS, EXAMPLES, type ViewerExample } from './viewerExamples';

interface Props {
  /** Theme classes of the viewer's sidebar. */
  ct: { header: string; muted: string; card: string; accentText: string };
  dark: boolean;
  current: string | null;
  /** The example that is being fetched or parsed. */
  loading: string | null;
  onLoad: (example: ViewerExample) => void;
}

const size = (e: ViewerExample): string => `${e.atoms.toLocaleString('en-US')} atoms${e.frames > 1 ? ` · ${e.frames} frames` : ''}`;

/** The example gallery of the Data tab: a card per example with a picture, and the story of the one on screen. */
const ViewerExamples: React.FC<Props> = ({ ct, dark, current, loading, onLoad }) => {
  const shown = EXAMPLES.find((e) => e.id === current);
  return (
    <section className="space-y-3" aria-labelledby="viewer-examples">
      <h3 id="viewer-examples" className={`text-sm font-bold tracking-tight ${ct.header}`}>Examples</h3>
      <div aria-live="polite">
        {shown && (
          <div className={`rounded-xl border p-3 text-xs leading-relaxed ${ct.card}`}>
            <p className={`font-bold ${ct.accentText}`}>{shown.title}</p>
            <p className="mt-1">{shown.text}</p>
            <p className={`mt-1.5 text-[11px] ${ct.muted}`}>{shown.source}</p>
          </div>
        )}
      </div>
      {EXAMPLE_GROUPS.map((g) => (
        <div key={g.id} className="space-y-2">
          <h4 className={`text-xs font-semibold ${ct.muted}`}>{g.label}</h4>
          <div className="grid grid-cols-2 gap-2.5">
            {EXAMPLES.filter((e) => e.group === g.id).map((e) => (
              <button
                key={e.id}
                type="button"
                onClick={() => onLoad(e)}
                aria-current={current === e.id ? 'true' : undefined}
                aria-busy={loading === e.id || undefined}
                className={`relative flex flex-col overflow-hidden rounded-xl border text-left shadow-sm transition-shadow hover:shadow-md ${ct.card} ${current === e.id ? `ring-2 ${dark ? 'ring-[#7fa66b]' : 'ring-[#4e7a41]'}` : ''}`}
              >
                <img
                  src={`${import.meta.env.BASE_URL}examples/thumbs/${e.id}.webp`}
                  alt=""
                  width={240}
                  height={150}
                  loading="lazy"
                  decoding="async"
                  className="block aspect-[8/5] w-full bg-[#151515] object-cover"
                />
                {loading === e.id && (
                  <span className="absolute right-2 top-2 rounded-full bg-black/60 p-1 text-white"><Loader2 size={14} className="animate-spin" /></span>
                )}
                <span className="block px-2.5 py-2">
                  <span className="block text-xs font-semibold leading-snug">{e.title}</span>
                  <span className={`mt-0.5 block text-[11px] ${ct.muted}`}>{size(e)}</span>
                </span>
              </button>
            ))}
          </div>
        </div>
      ))}
    </section>
  );
};

export default ViewerExamples;
