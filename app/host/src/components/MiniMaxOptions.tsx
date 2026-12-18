import { tr } from '../lib/i18n';

export type MiniMaxChoices = {
    cards: string;
    context: number;
    parallel: number;
    kv: string;
    hostMiB: string;
    kvTokens: string;
    thinking: boolean;
    cpu: boolean;
    lookup: boolean;
};

export function initialMiniMax(cards: readonly {index: number; vendor?: string}[] = [], context = 8192): MiniMaxChoices {
    return {
        cards: cards.filter(c => !c.vendor || c.vendor === 'nvidia').slice(0, 6).map(c => c.index).join(',') || '0',
        context, parallel: 1, kv: 'int8', thinking: true, cpu: false, lookup: false, hostMiB: '', kvTokens: '',
    };
}

export function MiniMaxOptions({ value, change, disabled }: {
    value: MiniMaxChoices;
    change: (next: MiniMaxChoices) => void;
    disabled?: boolean;
}) {
    const update = (delta: Partial<MiniMaxChoices>) => change({ ...value, ...delta });
    return <fieldset className="stack stack--md minimax-options" disabled={disabled}>
        <legend>{tr('Load settings')}</legend>
        <label className="input-field"><span>{tr('GPU numbers in layer order')}</span>
            <input className="st-input" spellCheck={false} placeholder="0,1" value={value.cards}
                onChange={e => update({ cards: e.target.value })} />
        </label>
        <div className="native-choice__row">
            <label className="input-field"><span>{tr('Context in tokens')}</span>
                <input className="st-input" type="number" min="1024" max="65536" value={value.context || ''}
                    onChange={e => update({ context: Number(e.target.value) })} />
            </label>
            <label className="input-field"><span>{tr('Conversation memory')}</span>
                <select className="st-input" value={value.kv} onChange={e => update({ kv: e.target.value })}>
                    <option value="int8">INT8</option><option value="k8v4">K8V4</option>
                    <option value="q4_0">Q4_0</option><option value="fp16">FP16</option>
                </select>
            </label>
            <label className="input-field"><span>{tr('Parallel requests')}</span>
                <input className="st-input" type="number" min="1" max="8" value={value.parallel || ''}
                    onChange={e => update({ parallel: Number(e.target.value) })} />
            </label>
        </div>
        <label><input type="checkbox" checked={value.thinking} onChange={e => update({ thinking: e.target.checked })}/> {tr('Thinking')}</label>
        <details>
            <summary>{tr('Expert cache and decoding')}</summary>
            <div className="stack stack--md">
                <label className="input-field"><span>{tr('Expert RAM limit in MiB')}</span>
                    <input className="st-input" type="number" min="0" placeholder={tr('Keep all remaining experts in RAM')}
                        value={value.hostMiB} onChange={e => update({ hostMiB: e.target.value })}/>
                    <small className="muted">{tr('A limit streams cold experts from the model file. Use a fast local SSD.')}</small>
                </label>
                <label className="input-field"><span>{tr('KV tokens in video memory')}</span>
                    <input className="st-input" type="number" min="1" max={value.context} placeholder={tr('Full context')}
                        value={value.kvTokens} onChange={e => update({ kvTokens: e.target.value })}/>
                    <small className="muted">{tr('A lower value keeps part of the conversation memory in RAM.')}</small>
                </label>
                <label><input type="checkbox" checked={value.cpu} onChange={e => update({ cpu: e.target.checked })}/> {tr('Use CPU workers for uncached experts')}</label>
                <label><input type="checkbox" checked={value.lookup} onChange={e => update({ lookup: e.target.checked })}/> {tr('Draft from repeated text')}</label>
            </div>
        </details>
    </fieldset>;
}
