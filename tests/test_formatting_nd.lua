--
-- N-D threshold summaries.
--

local numlua = require("numlua")

test("3-D outer-axis summary inserts an ellipsis row", function()
  local values = numlua.arange(1, 17):reshape(4, 2, 2)
  local text = numlua.array2string(values, { threshold = 5, edgeitems = 1 })
  assert_true(text:find("\n...\n", 1, true) ~= nil)
  assert_true(text:find("[[[1 2]", 1, true) ~= nil)
end)

test("3-D middle-axis summary omits middle rows", function()
  local values = numlua.arange(1, 17):reshape(2, 4, 2)
  local text = numlua.array2string(values, { threshold = 5, edgeitems = 1 })
  assert_true(text:find("...", 1, true) ~= nil)
  assert_true(text:find("[5 6]", 1, true) == nil)
end)

test("3-D inner-axis summary omits middle columns", function()
  local values = numlua.arange(1, 17):reshape(2, 2, 4)
  local text = numlua.array2string(values, { threshold = 5, edgeitems = 1 })
  assert_true(text:find("[1 ... 4]", 1, true) ~= nil)
end)

test("3-D summaries honor edgeitems zero", function()
  local values = numlua.arange(1, 17):reshape(2, 2, 4)
  assert_eq(numlua.array2string(values, {
    threshold = 5, edgeitems = 0,
  }), "[...]")
end)

test("3-D summaries pass through the formatter", function()
  local values = numlua.arange(1, 17):reshape(2, 2, 4)
  local text = numlua.array2string(values, {
    threshold = 5, edgeitems = 1,
    formatter = function(value) return "<" .. tostring(value) .. ">" end,
  })
  assert_true(text:find("<1> ... <4>", 1, true) ~= nil)
  assert_true(text:find("<13> ... <16>", 1, true) ~= nil)
end)
