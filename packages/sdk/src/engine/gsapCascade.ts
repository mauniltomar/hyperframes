import { parseGsapScriptAcornForWrite } from "@hyperframes/core/gsap-parser-acorn";
import { editAnimationsInScript } from "@hyperframes/core/gsap-writer-acorn";

type ParsedForWrite = NonNullable<ReturnType<typeof parseGsapScriptAcornForWrite>>;
type LocatedEntry = ParsedForWrite["located"][number];
type TimelineDecl = ParsedForWrite["timelineDeclaration"];

interface AstNode {
  type?: string;
  start?: number;
  end?: number;
  name?: string;
  value?: unknown;
  computed?: boolean;
  callee?: AstNode;
  object?: AstNode;
  property?: AstNode;
  arguments?: AstNode[];
  properties?: AstNode[];
  key?: AstNode;
  body?: AstNode | AstNode[];
  __hfSiteStart?: number;
  __hfOrder?: number;
}

const DEFAULT_GSAP_DURATION = 0.5;
const TIME_EPSILON = 1e-9;

const NON_PLAIN_TIMING_KEYS = new Set(["delay", "repeat", "repeatDelay", "stagger", "keyframes"]);

const CONTROL_FLOW_NODES = new Set([
  "IfStatement",
  "ConditionalExpression",
  "SwitchCase",
  "LogicalExpression",
  "ForStatement",
  "ForInStatement",
  "ForOfStatement",
  "WhileStatement",
  "DoWhileStatement",
  "TryStatement",
  "CatchClause",
  "FunctionDeclaration",
  "FunctionExpression",
  "ArrowFunctionExpression",
]);

const FUNCTION_NODES = new Set([
  "FunctionDeclaration",
  "FunctionExpression",
  "ArrowFunctionExpression",
]);

const HARMLESS_TIMELINE_METHODS = new Set([
  "pause",
  "paused",
  "play",
  "reverse",
  "restart",
  "resume",
  "kill",
  "eventCallback",
  "timeScale",
  "yoyo",
  "repeatDelay",
]);

const CHILD_POS_ARG: Readonly<Record<string, number>> = {
  add: 1,
  call: 2,
  addPause: 0,
};

const CURSOR_OFFSET_RE = /^([+-])=\s*(\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?(%?)$/;
const LABEL_OFFSET_RE = /^(.+?)\s*([+-])=\s*(\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?(%?)$/;

type RawTimelineItem =
  | {
      kind: "tween";
      site: number;
      order: number;
      locatedIndex: number;
      position: number | string | undefined;
      positionUnresolved: boolean;
      knownDuration: number | null;
      unconditional: boolean;
    }
  | {
      kind: "label";
      site: number;
      order: number;
      name: string | null;
      position: number | string | undefined;
      positionUnresolved: boolean;
    }
  | {
      kind: "child";
      site: number;
      order: number;
      position: number | string | undefined;
      positionUnresolved: boolean;
    }
  | {
      kind: "inspect";
      site: number;
      order: number;
      method: string;
    };

type TimelineItem = RawTimelineItem & { seq: number };

interface LabelState {
  exact: number | null;
  unchanged: boolean;
}

interface TimelineState {
  cursorMin: number;
  cursorMax: number;
  recentSeqs: number[];
  labels: Map<string, LabelState>;
}

interface BaselineStep {
  start: number | null;
  end: number | null;
  negativeStart: boolean;
  unknownPosition: boolean;
  cursorMin: number;
  cursorMax: number;
  recentSeqs: number[];
  labelAutoCreated: boolean;
  labelExact: number | null;
}

type ParsedPosition =
  | { kind: "absolute"; time: number }
  | { kind: "negative" }
  | { kind: "recent"; negative: boolean }
  | { kind: "cursor"; delta: number | null; negative: boolean }
  | { kind: "label"; name: string; delta: number | null; negative: boolean }
  | { kind: "unknown" };

function isAstNode(value: unknown): value is AstNode {
  return typeof value === "object" && value !== null && "type" in value;
}

function approxEq(a: number, b: number): boolean {
  return Math.abs(a - b) <= TIME_EPSILON;
}

function spanInside(node: AstNode, outer: { start: number; end: number }): boolean {
  return (
    typeof node.start === "number" &&
    typeof node.end === "number" &&
    node.start >= outer.start &&
    node.end <= outer.end
  );
}

function propKeyName(prop: AstNode): string | null {
  if (prop.type !== "Property" || !prop.key) return null;
  if (!prop.computed && prop.key.type === "Identifier" && typeof prop.key.name === "string") {
    return prop.key.name;
  }
  return prop.key.type === "Literal" && typeof prop.key.value === "string" ? prop.key.value : null;
}

function hasPlainObjectTiming(node: AstNode | undefined): boolean {
  if (!node || node.type !== "ObjectExpression" || !Array.isArray(node.properties)) return false;
  for (const prop of node.properties) {
    if (prop.type === "SpreadElement") return false;
    const key = propKeyName(prop);
    if (key === null || NON_PLAIN_TIMING_KEYS.has(key)) return false;
  }
  return true;
}

function walkAst(root: unknown, visit: (node: AstNode) => void): void {
  if (!isAstNode(root)) return;
  visit(root);
  for (const value of Object.values(root)) {
    if (Array.isArray(value)) {
      for (const item of value) walkAst(item, visit);
    } else if (isAstNode(value)) {
      walkAst(value, visit);
    }
  }
}

function isGsapTimelineCallee(callee: AstNode | undefined): boolean {
  if (callee?.type !== "MemberExpression") return false;
  return (
    callee.object?.type === "Identifier" &&
    callee.object.name === "gsap" &&
    callee.property?.name === "timeline"
  );
}

function isGsapTimelineInit(node: AstNode, decl: TimelineDecl): boolean {
  if (!decl || node.type !== "CallExpression") return false;
  return spanInside(node, decl) && isGsapTimelineCallee(node.callee);
}

function isPlainConfigProp(prop: AstNode): boolean {
  if (prop.type === "SpreadElement") return false;
  const key = propKeyName(prop);
  if (key === "defaults") return hasPlainObjectTiming(prop.value as AstNode | undefined);
  return key === null || !NON_PLAIN_TIMING_KEYS.has(key);
}

function hasPlainTimelineConfig(config: AstNode | undefined): boolean {
  if (!config) return true;
  if (config.type !== "ObjectExpression" || !Array.isArray(config.properties)) return false;
  return config.properties.every(isPlainConfigProp);
}

function timelineHasPlainDefaults(parsed: ParsedForWrite): boolean {
  if (!parsed.timelineDeclaration) return true;
  let plain = true;
  walkAst(parsed.ast, (node) => {
    if (plain && isGsapTimelineInit(node, parsed.timelineDeclaration)) {
      plain = hasPlainTimelineConfig(node.arguments?.[0]);
    }
  });
  return plain;
}

function isTimelineCallRoot(node: AstNode, parsed: ParsedForWrite, script: string): boolean {
  let obj = node.callee?.object;
  while (obj?.type === "CallExpression") {
    if (isGsapTimelineInit(obj, parsed.timelineDeclaration)) return true;
    obj = obj.callee?.object;
  }
  if (!obj || typeof obj.start !== "number" || typeof obj.end !== "number") return false;
  return script.slice(obj.start, obj.end).trim() === parsed.timelineVar;
}

function callSite(node: AstNode): number {
  if (typeof node.__hfSiteStart === "number") return node.__hfSiteStart;
  const propStart = node.callee?.property?.start;
  if (typeof propStart === "number") return propStart;
  return typeof node.start === "number" ? node.start : 0;
}

function callOrder(node: AstNode): number {
  return typeof node.__hfOrder === "number" ? node.__hfOrder : -Infinity;
}

function findTimelineScopeOwner(ast: unknown, decl: TimelineDecl): AstNode | null {
  if (!isAstNode(ast)) return null;
  if (!decl) return ast;
  let owner: AstNode = ast;
  walkAst(ast, (node) => {
    if (
      node.type &&
      FUNCTION_NODES.has(node.type) &&
      spanInside(decl, node as { start: number; end: number })
    ) {
      owner = node;
    }
  });
  return owner;
}

function isUnconditionalTween(entry: LocatedEntry, owner: AstNode | null): boolean {
  const ancestors: unknown[] = Array.isArray(entry.call.ancestors) ? entry.call.ancestors : [];
  const startIdx = owner ? ancestors.indexOf(owner) + 1 : 0;
  for (let i = Math.max(0, startIdx); i < ancestors.length - 1; i++) {
    const ancestor = ancestors[i];
    if (isAstNode(ancestor) && ancestor.type && CONTROL_FLOW_NODES.has(ancestor.type)) {
      return false;
    }
  }
  return true;
}

function resolveArgPosition(
  arg: AstNode | undefined,
  parsed: ParsedForWrite,
): { position: number | string | undefined; positionUnresolved: boolean } {
  if (!arg) return { position: undefined, positionUnresolved: false };
  const val = parsed.resolve(arg);
  if ((typeof val === "number" && Number.isFinite(val)) || typeof val === "string") {
    return { position: val, positionUnresolved: false };
  }
  return { position: undefined, positionUnresolved: true };
}

function tweenKnownDuration(entry: LocatedEntry, plainDefaults: boolean): number | null {
  if (!plainDefaults || entry.animation.durationUnresolved) return null;
  if (!hasPlainObjectTiming(entry.call.varsArg)) return null;
  if (
    entry.animation.method === "fromTo" &&
    entry.call.fromArg &&
    !hasPlainObjectTiming(entry.call.fromArg)
  ) {
    return null;
  }
  return entry.animation.method === "set" ? 0 : (entry.animation.duration ?? DEFAULT_GSAP_DURATION);
}

function memberMethodName(callee: AstNode): string {
  if (callee.computed || callee.property?.type !== "Identifier") return "";
  return callee.property.name ?? "";
}

function sideCallItem(node: AstNode, parsed: ParsedForWrite): RawTimelineItem | null {
  if (node.callee?.type !== "MemberExpression") return null;
  const method = memberMethodName(node.callee);
  if (HARMLESS_TIMELINE_METHODS.has(method)) return null;
  const base = { site: callSite(node), order: callOrder(node) };
  const args = node.arguments ?? [];
  if (method === "addLabel") {
    const rawName = args[0] ? parsed.resolve(args[0]) : undefined;
    return {
      kind: "label",
      ...base,
      name: typeof rawName === "string" ? rawName : null,
      ...resolveArgPosition(args[1], parsed),
    };
  }
  const childPosArg = CHILD_POS_ARG[method];
  if (childPosArg !== undefined) {
    return { kind: "child", ...base, ...resolveArgPosition(args[childPosArg], parsed) };
  }
  return { kind: "inspect", ...base, method };
}

function collectTimelineItems(parsed: ParsedForWrite, script: string): TimelineItem[] {
  const plainDefaults = timelineHasPlainDefaults(parsed);
  const owner = findTimelineScopeOwner(parsed.ast, parsed.timelineDeclaration);
  const tweenNodes = new Set<unknown>();
  const rawItems: RawTimelineItem[] = [];

  for (let i = 0; i < parsed.located.length; i++) {
    const entry = parsed.located[i]!;
    tweenNodes.add(entry.call.node);
    if (entry.animation.global) continue;
    const rawPos = entry.animation.implicitPosition ? undefined : entry.animation.position;
    const positionUnresolved = typeof rawPos === "string" && rawPos.startsWith("__raw:");
    rawItems.push({
      kind: "tween",
      site: callSite(entry.call.node),
      order: callOrder(entry.call.node),
      locatedIndex: i,
      position: positionUnresolved ? undefined : rawPos,
      positionUnresolved,
      knownDuration: tweenKnownDuration(entry, plainDefaults),
      unconditional: isUnconditionalTween(entry, owner),
    });
  }

  if (parsed.hasTimeline) {
    walkAst(parsed.ast, (node) => {
      if (node.type !== "CallExpression" || tweenNodes.has(node)) return;
      if (!isTimelineCallRoot(node, parsed, script)) return;
      const item = sideCallItem(node, parsed);
      if (item) rawItems.push(item);
    });
  }

  rawItems.sort((a, b) => a.site - b.site || a.order - b.order);
  return rawItems.map((item, seq) => ({ ...item, seq }));
}

function parseDelta(sign: string, numStr: string, pct: string): number | null {
  if (pct === "%") return null;
  const value = Number.parseFloat(numStr);
  return Number.isFinite(value) ? (sign === "-" ? -value : value) : null;
}

function parseLabelWithOffset(
  trimmed: string,
  labels: ReadonlyMap<string, LabelState>,
): ParsedPosition {
  const labelMatch = LABEL_OFFSET_RE.exec(trimmed);
  const name = labelMatch?.[1]?.trim() ?? "";
  if (!labelMatch || !name) return { kind: "label", name: trimmed, delta: 0, negative: false };
  const negative = labelMatch[2] === "-";
  const delta = parseDelta(labelMatch[2]!, labelMatch[3]!, labelMatch[4]!);
  if (!labels.has(name) && Number.isFinite(Number(name))) {
    if (delta === null) return { kind: "unknown" };
    const time = Number(name) + delta;
    return time >= 0 ? { kind: "absolute", time } : { kind: "negative" };
  }
  return { kind: "label", name, delta, negative };
}

function parseStringPosition(
  trimmed: string,
  labels: ReadonlyMap<string, LabelState>,
): ParsedPosition {
  if (!trimmed) return { kind: "cursor", delta: 0, negative: false };
  if (trimmed.startsWith("<") || trimmed.startsWith(">")) {
    return { kind: "recent", negative: trimmed.includes("-") };
  }
  const cursorMatch = CURSOR_OFFSET_RE.exec(trimmed);
  if (cursorMatch) {
    return {
      kind: "cursor",
      delta: parseDelta(cursorMatch[1]!, cursorMatch[2]!, cursorMatch[3]!),
      negative: cursorMatch[1] === "-",
    };
  }
  if (labels.has(trimmed)) return { kind: "label", name: trimmed, delta: 0, negative: false };
  const numeric = Number(trimmed);
  if (Number.isFinite(numeric)) {
    return numeric >= 0 ? { kind: "absolute", time: numeric } : { kind: "negative" };
  }
  return parseLabelWithOffset(trimmed, labels);
}

function parsePositionSpec(
  position: number | string | undefined,
  positionUnresolved: boolean,
  labels: ReadonlyMap<string, LabelState>,
): ParsedPosition {
  if (positionUnresolved) return { kind: "unknown" };
  if (position === undefined) return { kind: "cursor", delta: 0, negative: false };
  if (typeof position === "number") {
    if (!Number.isFinite(position)) return { kind: "unknown" };
    return position >= 0 ? { kind: "absolute", time: position } : { kind: "negative" };
  }
  return parseStringPosition(position.trim(), labels);
}

function createState(): TimelineState {
  return { cursorMin: 0, cursorMax: 0, recentSeqs: [], labels: new Map() };
}

function sameSeqs(a: readonly number[], b: readonly number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

function exactCursor(state: TimelineState): number | null {
  return state.cursorMin === state.cursorMax ? state.cursorMin : null;
}

function applyDelta(base: number | null, delta: number | null): number | null {
  if (base === null || delta === null) return null;
  const value = base + delta;
  return value >= 0 ? value : null;
}

function advanceTimelineState(
  state: TimelineState,
  item: Exclude<TimelineItem, { kind: "inspect" }>,
  start: number | null,
): void {
  if (item.kind === "label") {
    if (item.name) state.labels.set(item.name, { exact: start, unchanged: true });
    return;
  }
  if (item.kind === "tween" && item.unconditional) {
    state.recentSeqs = [item.seq];
  } else {
    state.recentSeqs = [...state.recentSeqs, item.seq];
  }
  if (
    item.kind === "tween" &&
    start !== null &&
    item.knownDuration !== null &&
    item.unconditional
  ) {
    const end = start + item.knownDuration;
    state.cursorMin = Math.max(state.cursorMin, end);
    state.cursorMax = Math.max(state.cursorMax, end);
    return;
  }
  state.cursorMax = Infinity;
}

function resolveBaselineSpec(
  state: TimelineState,
  spec: ParsedPosition,
): { start: number | null; labelAutoCreated: boolean; labelExact: number | null } {
  if (spec.kind === "absolute") {
    return { start: spec.time, labelAutoCreated: false, labelExact: null };
  }
  if (spec.kind === "cursor") {
    return {
      start: applyDelta(exactCursor(state), spec.delta),
      labelAutoCreated: false,
      labelExact: null,
    };
  }
  if (spec.kind !== "label") {
    return { start: null, labelAutoCreated: false, labelExact: null };
  }
  const existing = state.labels.get(spec.name);
  if (existing) {
    return {
      start: applyDelta(existing.exact, spec.delta),
      labelAutoCreated: false,
      labelExact: existing.exact,
    };
  }
  const labelExact = exactCursor(state);
  state.labels.set(spec.name, { exact: labelExact, unchanged: true });
  return {
    start: applyDelta(labelExact, spec.delta),
    labelAutoCreated: true,
    labelExact,
  };
}

function evaluateBaselineItem(
  state: TimelineState,
  item: Exclude<TimelineItem, { kind: "inspect" }>,
): BaselineStep {
  const spec = parsePositionSpec(item.position, item.positionUnresolved, state.labels);
  const { start, labelAutoCreated, labelExact } = resolveBaselineSpec(state, spec);
  const end =
    item.kind === "tween" && start !== null && item.knownDuration !== null
      ? start + item.knownDuration
      : null;

  const negativeStart =
    spec.kind === "negative" ||
    (start === null && spec.kind !== "absolute" && spec.kind !== "unknown" && spec.negative);

  return {
    start,
    end,
    negativeStart,
    unknownPosition: spec.kind === "unknown",
    cursorMin: state.cursorMin,
    cursorMax: state.cursorMax,
    recentSeqs: state.recentSeqs,
    labelAutoCreated,
    labelExact,
  };
}

function buildBaseline(items: readonly TimelineItem[]): Map<number, BaselineStep> {
  const steps = new Map<number, BaselineStep>();
  const state = createState();

  for (const item of items) {
    if (item.kind === "inspect") {
      steps.set(item.seq, {
        start: null,
        end: null,
        negativeStart: false,
        unknownPosition: false,
        cursorMin: state.cursorMin,
        cursorMax: state.cursorMax,
        recentSeqs: state.recentSeqs,
        labelAutoCreated: false,
        labelExact: null,
      });
      continue;
    }
    const step = evaluateBaselineItem(state, item);
    steps.set(item.seq, step);
    advanceTimelineState(state, item, step.start);
  }

  return steps;
}

interface CandidateContext {
  state: TimelineState;
  removedMaxEnd: number;
  anyRemovedBefore: boolean;
}

function cursorUnchanged(ctx: CandidateContext, base: BaselineStep): boolean {
  if (!ctx.anyRemovedBefore) return true;
  const current = exactCursor(ctx.state);
  const baseExact = base.cursorMin === base.cursorMax ? base.cursorMin : null;
  if (current !== null && baseExact !== null) return approxEq(current, baseExact);
  return ctx.removedMaxEnd <= ctx.state.cursorMin;
}

function checkLabelSpec(
  ctx: CandidateContext,
  base: BaselineStep,
  name: string,
  delta: number | null,
): { unchanged: boolean; start: number | null } {
  const existing = ctx.state.labels.get(name);
  if (existing) {
    return {
      unchanged: !base.labelAutoCreated && existing.unchanged,
      start: applyDelta(existing.exact, delta),
    };
  }
  const exact = exactCursor(ctx.state);
  const unchanged = base.labelAutoCreated
    ? cursorUnchanged(ctx, base)
    : exact !== null && base.labelExact !== null && approxEq(exact, base.labelExact);
  ctx.state.labels.set(name, { exact, unchanged });
  return { unchanged, start: applyDelta(exact, delta) };
}

function checkItemTiming(
  ctx: CandidateContext,
  item: Exclude<TimelineItem, { kind: "inspect" }>,
  base: BaselineStep,
): { unchanged: boolean; start: number | null } {
  const spec = parsePositionSpec(item.position, item.positionUnresolved, ctx.state.labels);
  if (spec.kind === "absolute") return { unchanged: true, start: spec.time };
  if (spec.kind === "recent") {
    const unchanged = sameSeqs(ctx.state.recentSeqs, base.recentSeqs);
    return { unchanged, start: unchanged ? base.start : null };
  }
  if (spec.kind === "cursor") {
    const unchanged = cursorUnchanged(ctx, base);
    return { unchanged, start: unchanged ? applyDelta(exactCursor(ctx.state), spec.delta) : null };
  }
  if (spec.kind === "label") return checkLabelSpec(ctx, base, spec.name, spec.delta);
  return { unchanged: !ctx.anyRemovedBefore, start: null };
}

function inspectUnchanged(ctx: CandidateContext, method: string, base: BaselineStep): boolean {
  if (!ctx.anyRemovedBefore) return true;
  if (method === "duration" || method === "totalDuration") return cursorUnchanged(ctx, base);
  return false;
}

function stepCandidateItem(
  ctx: CandidateContext,
  item: TimelineItem,
  base: BaselineStep,
  removed: ReadonlySet<number>,
  hasSurvivors: boolean,
): boolean {
  if (item.kind === "tween" && removed.has(item.locatedIndex)) {
    if (base.unknownPosition && hasSurvivors) return false;
    ctx.anyRemovedBefore = true;
    ctx.removedMaxEnd = base.end !== null ? Math.max(ctx.removedMaxEnd, base.end) : Infinity;
    return true;
  }
  if (item.kind === "inspect") return inspectUnchanged(ctx, item.method, base);
  const { unchanged, start } = checkItemTiming(ctx, item, base);
  if (!unchanged) return false;
  advanceTimelineState(ctx.state, item, start);
  return true;
}

function preservesTiming(
  items: readonly TimelineItem[],
  baseline: ReadonlyMap<number, BaselineStep>,
  removed: ReadonlySet<number>,
): boolean {
  const hasSurvivors = items.length > removed.size;
  if (hasSurvivors && items.some((item) => baseline.get(item.seq)!.negativeStart)) {
    return false;
  }
  const ctx: CandidateContext = {
    state: createState(),
    removedMaxEnd: 0,
    anyRemovedBefore: false,
  };
  return items.every((item) =>
    stepCandidateItem(ctx, item, baseline.get(item.seq)!, removed, hasSurvivors),
  );
}

function selectSafeTimelineIndices(
  parsed: ParsedForWrite,
  script: string,
  timelineIndices: readonly number[],
): Set<number> {
  if (timelineIndices.length === 0) return new Set();
  const items = collectTimelineItems(parsed, script);
  const baseline = buildBaseline(items);
  const all = new Set(timelineIndices);
  if (preservesTiming(items, baseline, all)) return all;

  const safe = new Set<number>();
  for (let i = timelineIndices.length - 1; i >= 0; i--) {
    const idx = timelineIndices[i]!;
    safe.add(idx);
    if (!preservesTiming(items, baseline, safe)) safe.delete(idx);
  }
  return safe;
}

function selectUniqueRemovalIds(
  located: readonly LocatedEntry[],
  chosen: ReadonlySet<number>,
): string[] {
  const keptIdsBefore = new Set<string>();
  const removeIds: string[] = [];
  for (let i = 0; i < located.length; i++) {
    const entry = located[i]!;
    if (entry.sharedIds) continue;
    if (chosen.has(i)) {
      if (!keptIdsBefore.has(entry.id)) removeIds.push(entry.id);
    } else {
      keptIdsBefore.add(entry.id);
    }
  }
  return removeIds;
}

function pickSafeRemovals(
  parsed: ParsedForWrite,
  script: string,
  selectors: ReadonlySet<string>,
): string[] {
  const globalIndices: number[] = [];
  const timelineIndices: number[] = [];
  for (let i = 0; i < parsed.located.length; i++) {
    const entry = parsed.located[i]!;
    if (entry.sharedIds || entry.call.selectorPartial) continue;
    if (!selectors.has(entry.animation.targetSelector)) continue;
    if (entry.animation.global) globalIndices.push(i);
    else timelineIndices.push(i);
  }
  const safeTimeline = selectSafeTimelineIndices(parsed, script, timelineIndices);
  return selectUniqueRemovalIds(parsed.located, new Set([...globalIndices, ...safeTimeline]));
}

export function cascadeRemoveAnimations(script: string, selectors: ReadonlySet<string>): string {
  if (selectors.size === 0) return script;
  let current = script;
  for (;;) {
    const parsed = parseGsapScriptAcornForWrite(current);
    if (!parsed) return current;
    const remove = pickSafeRemovals(parsed, current, selectors);
    if (remove.length === 0) return current;
    const next = editAnimationsInScript(current, { remove });
    if (next === current) return current;
    current = next;
  }
}
