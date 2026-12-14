const units: Record<string, number> = {one: 1, two: 2, three: 3, four: 4, five: 5,
  six: 6, seven: 7, eight: 8, nine: 9};
const small: Record<string, number> = {ten: 10, eleven: 11, twelve: 12,
  thirteen: 13, fourteen: 14, fifteen: 15, sixteen: 16, seventeen: 17,
  eighteen: 18, nineteen: 19, twenty: 20, thirty: 30, forty: 40,
  fifty: 50, sixty: 60, seventy: 70, eighty: 80, ninety: 90};
const unitWords = Object.keys(units).join("|");
const smallWords = Object.keys(small).join("|");
const hundreds = new RegExp(
  `\\b(${unitWords})\\s+hundred(?:\\s+(?:and\\s+)?(${smallWords}|${unitWords})(?:[-\\s]+(${unitWords}))?)?\\b`,
  "gi",
);
const unparsedMagnitude = new RegExp(
  `\\b(?:\\d[\\d,]*|${unitWords}|${smallWords}|hundred)[\\s,-]+(?:grand|thousand|million|billion)\\b`,
  "i",
);

function hasUnparsedMagnitude(text: string): boolean {
  return unparsedMagnitude.test(text) || /\b\d[\d,]*(?:\.\d+)?\s*[kmb]\b/i.test(text);
}

function normalizeSpokenAmounts(text: string): string {
  return text.replace(hundreds, (_match, base: string, remainder?: string, unit?: string) =>
    String(units[base.toLowerCase()] * 100
      + (remainder ? (small[remainder.toLowerCase()] ?? units[remainder.toLowerCase()]) : 0)
      + (unit ? units[unit.toLowerCase()] : 0)));
}

export function transactionAmount(text: string): number | undefined {
  if (hasUnparsedMagnitude(text)) return undefined;
  const masked = normalizeSpokenAmounts(text.toLowerCase())
    .replace(/\b\d{4}-\d{2}-\d{2}\b/g, " ")
    .replace(/\b\d+(?:\.\d+)?\s*[/:-]\s*\d+(?:\.\d+)?\b/g, " ")
    .replace(/\b\d+(?:\.\d+)?\s*(?:%|percent\b)/g, " ");
  const directPattern = /\b(?:spent|spend|paid|pay|bought|record|add|log|cost(?:\s+me)?|total(?:\s+(?:was|is))?)\s+(?:(?:about|around|exactly)\s+)?(?:(?:ntd|twd)\s*)?(\d[\d,]*(?:\.\d+)?)/g;
  const direct = [...masked.matchAll(directPattern)]
    .map((match) => Number(match[1].replaceAll(",", "")))
    .filter(Number.isFinite);
  const uniqueDirect = [...new Set(direct)];
  if (uniqueDirect.length === 1) return uniqueDirect[0];
  if (uniqueDirect.length > 1) return undefined;

  const withoutShares = masked.replace(
    /\b(?:(?:my|your|her|his|our)\s+)?(?:share|owe|owed|each)\b[^.!?]{0,20}(?:(?:ntd|twd)\s*)?\d[\d,]*(?:\.\d+)?\s*(?:ntd|twd|dollars?)?/g,
    " ",
  );
  const currencyPattern = /(?:\b(?:ntd|twd)\s*)(\d[\d,]*(?:\.\d+)?)|(\d[\d,]*(?:\.\d+)?)\s*(?:ntd|twd|dollars?\b)/g;
  const currencyCandidates = [...withoutShares.matchAll(currencyPattern)]
    .map((match) => Number((match[1] ?? match[2]).replaceAll(",", "")))
    .filter(Number.isFinite);
  const uniqueCurrency = [...new Set(currencyCandidates)];
  return uniqueCurrency.length === 1 ? uniqueCurrency[0] : undefined;
}

function isQuestion(text: string): boolean {
  return /^(?:who|what|when|where|why|how|did|do|does|is|are|was|were|have|has|can|could|would|should)\b/.test(
    text.trim().toLowerCase(),
  );
}

export function authorizesExpense(text: string): boolean {
  if (hasUnparsedMagnitude(text)) return false;
  const words = normalizeSpokenAmounts(text.trim().toLowerCase());
  const directRecord = /^(?:(?:(?:can|could|would) you\s+(?:please\s+)?)|(?:please\s+))?(?:record|add|log)\b/.test(words);
  const nonExpenseRecord = directRecord
    && /\b(?:budget|estimate|forecast|plan|planned|goal|note|reminder|task|savings|deposit|transfer)\b/.test(words);
  const statement = words.replace(/^(?:can|could|would) you\s+(?:please\s+)?/, "");
  const deniedContext = /\b(?:not|never|maybe|perhaps|possibly|probably)\b/.test(statement)
    || /\b(?:don['’]t|didn['’]t|haven['’]t|won['’]t|can['’]t)\b/.test(statement)
    || /\b(?:may|might|could|would|should|will)\b[^.!?]{0,30}\b(?:pay|spend|buy|record|add|log)\b/.test(statement)
    || /\b(?:plan|intend|need|want|going)\b[^.!?]{0,30}\b(?:to\s+)?(?:pay|spend|buy|record|add|log)\b/.test(statement)
    || /\b(?:if|whether)\s+(?:i|we)\b/.test(statement)
    || /\b(?:every|daily|weekly|monthly|usually|regularly|per)\b/.test(statement);
  if ((isQuestion(words) && !directRecord) || nonExpenseRecord || /\btomorrow\b/.test(words)
      || deniedContext) {
    return false;
  }
  const explicitRecord = directRecord;
  const firstPersonSpend = /\b(?:i|we)\s+(?:(?:just|have)\s+)?(?:spent|paid|bought)\b/.test(words);
  return transactionAmount(words) !== undefined
    && (explicitRecord || firstPersonSpend);
}
