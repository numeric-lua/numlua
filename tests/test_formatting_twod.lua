--
-- 2-D threshold summaries and nested line wrapping.
--

local numlua = require("numlua")

local function matrix()
  return numlua.array({
    { 1, 2, 3, 4 }, { 5, 6, 7, 8 },
    { 9, 10, 11, 12 }, { 13, 14, 15, 16 },
  }, { dtype = "int64" })
end

test("2-D threshold summarizes rows", function()
  local text = numlua.array2string(matrix(), { threshold = 5, edgeitems = 1 })
  assert_eq(text, "[[1 ... 4]\n[...]\n[13 ... 16]]")
end)

test("2-D threshold summarizes columns", function()
  local text = numlua.array2string(matrix(), { threshold = 5, edgeitems = 1 })
  assert_true(text:find("...", 1, true) ~= nil)
  assert_true(text:find("2", 1, true) == nil)
end)

test("nested max_line_width wraps each row", function()
  local text = numlua.array2string(numlua.array({
    { 1, 2, 3 }, { 4, 5, 6 },
  }, { dtype = "int64" }), { max_line_width = 3 })
  assert_eq(text, "[[1 2\n3]\n[4 5\n6]]")
end)

test("edgeitems zero produces placeholder-only summaries", function()
  local text = numlua.array2string(matrix(), { threshold = 5, edgeitems = 0 })
  assert_eq(text, "[[...]]")
end)

test("2-D summaries pass through the formatter", function()
  local text = numlua.array2string(matrix(), {
    threshold = 5, edgeitems = 1,
    formatter = function(value) return "<" .. tostring(value) .. ">" end,
  })
  assert_eq(text, "[[<1> ... <4>]\n[...]\n[<13> ... <16>]]")
end)
