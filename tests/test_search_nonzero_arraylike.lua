--
-- Array-like inputs for nonzero/search helpers.
--

local numlua = require("numlua")

test("nonzero accepts a table", function()
  local rows, cols = numlua.nonzero({ { 0, 1 }, { 2, 0 } })
  assert_tensor(rows, { 1, 2 })
  assert_tensor(cols, { 2, 1 })
end)

test("argwhere accepts a table", function()
  assert_tensor(numlua.argwhere({ 0, 1, 0, 2 }),
    { { 2 }, { 4 } })
end)

test("flatnonzero accepts a table", function()
  assert_tensor(numlua.flatnonzero({ 0, 3, 0 }), { 2 })
end)

test("count_nonzero accepts a table", function()
  assert_eq(numlua.count_nonzero({ 0, 1, 2 }):item(), 2)
end)

test("searchsorted accepts tables", function()
  assert_tensor(numlua.searchsorted({ 1, 3, 5 }, { 2, 4 }),
    { 2, 3 })
end)
