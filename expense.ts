import { authorizesExpense, transactionAmount } from "./extensions/finance_policy.ts";

const text = process.argv[2] ?? "";
const amount = transactionAmount(text);
console.log(authorizesExpense(text) && amount !== undefined && amount > 0
  ? `Preview only: ${amount} Taiwan dollars. Nothing saved.`
  : "No expense proposed.");
