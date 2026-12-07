#ifndef __WINE_SERVER_LIST_H
#define __WINE_SERVER_LIST_H

struct list {
    struct list *next;
    struct list *prev;
};
int list_empty(const struct list *list);

/* initialize a list */
void list_init(struct list *list);

/* add an element after the specified one */
void list_add_after(struct list *elem, struct list *to_add);

/* add an element before the specified one */
void list_add_before(struct list *elem, struct list *to_add);
/* add element at the head of the list */
void list_add_head(struct list *list, struct list *elem);
/* add element at the tail of the list */
void list_add_tail(struct list *list, struct list *elem);

/* remove an element from its list */
void list_remove(struct list *elem);

/* get the next element */
struct list *list_next(const struct list *list, const struct list *elem);

/* get the previous element */
struct list *list_prev(const struct list *list, const struct list *elem);

/* get the first element */
struct list *list_head(const struct list *list);
/* get the last element */
struct list *list_tail(const struct list *list);

/* count the elements of a list */
unsigned int list_count(const struct list *list);

/* move all elements from src to the tail of dst */
void list_move_tail(struct list *dst, struct list *src);

/* move all elements from src to the head of dst */
void list_move_head(struct list *dst, struct list *src);
#endif
