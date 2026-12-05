const signIn = document.getElementById("sign-in");
const token = document.getElementById("token");
const submit = signIn.querySelector("button");
const status = document.getElementById("admin-status");
const output = document.getElementById("admin-output");

signIn.addEventListener("submit", async (event) => {
  event.preventDefault();
  submit.disabled = true;
  output.hidden = true;
  status.textContent = "Checking status…";
  const authorization = "Bearer " + token.value;
  token.value = "";
  try {
    const response = await fetch("/api/admin/status", { headers: { Authorization: authorization } });
    const data = await response.json();
    if (!response.ok) {
      status.textContent = data.detail;
      return;
    }
    status.textContent = "System status loaded. Artifact presence alone does not verify model readiness.";
    output.textContent = JSON.stringify(data, null, 2);
    output.hidden = false;
  } catch {
    status.textContent = "The local service could not be reached.";
  } finally {
    submit.disabled = false;
  }
});
