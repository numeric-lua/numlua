--
-- Stable sort/argsort.
--

local numlua = require("numlua")

test("argsort stable preserves tie order", function()
  local values = numlua.array({ 2, 1, 2, 1 }, { dtype = "int64" })
  assert_tensor(numlua.argsort(values, nil, false, true), { 2, 4, 1, 3 })
end)

test("sort stable returns sorted values", function()
  local values = numlua.array({ 3, 1, 2, 1 }, { dtype = "int64" })
  assert_tensor(numlua.sort(values, nil, false, true), { 1, 1, 2, 3 })
end)

test("stable descending preserves tie order", function()
  local values = numlua.array({ 1, 2, 1, 2 }, { dtype = "int64" })
  assert_tensor(numlua.argsort(values, nil, true, true), { 2, 4, 1, 3 })
end)

test("stable sort supports a matrix axis", function()
  local values = numlua.array({
    { 2, 1, 2 }, { 1, 1, 0 },
  }, { dtype = "int64" })
  assert_tensor(numlua.argsort(values, 2, false, true),
    { { 2, 1, 3 }, { 3, 1, 2 } })
  assert_tensor(numlua.sort(values, 2, false, true),
    { { 1, 2, 2 }, { 0, 1, 1 } })
end)

test("sort validates the stable flag", function()
  local values = numlua.array({ 1, 2 })
  assert_error(function() numlua.sort(values, nil, false, 1) end, "stable")
  assert_error(function() numlua.argsort(values, nil, false, 1) end,
    "stable")
  assert_tensor(numlua.sort(values, nil, false, false), { 1, 2 })
end)
