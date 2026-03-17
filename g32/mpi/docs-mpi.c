#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <omp.h>
#include <float.h>
#define MAX_LINE 65536


int c, d, s;
double **matrix;

void read_file(char *file) {
    FILE *f = fopen(file, "r");

    if (f == NULL) {
        printf("Error opening file\n");
        exit(1);
    }

    char line[MAX_LINE];
    int count = 0;

    while (fgets(line, MAX_LINE, f) != NULL) {

        if (count == 0) {
            char *cab = strtok(line, " ");
            char *doc = strtok(NULL, " ");
            char *sub = strtok(NULL, " ");

            c = atoi(cab);
            d = atoi(doc);
            s = atoi(sub);

            // Coalescent memory allocation
            matrix = malloc(d * sizeof(double *));

            matrix[0] = malloc(d * s * sizeof(double));

            for (int i = 1; i < d; i++)
            {
                matrix[i] = matrix[0] + i * s;
            }
        }
        else {
            char *id = strtok(line, " ");
            int id_int = atoi(id);

            for (int i = 0; i < s; i++) {
                char *score_s = strtok(NULL, " "); 
                double score = atof(score_s);

                matrix[id_int][i] = score;
            }

        }

        count++;
    }

    fclose(f);
}

int new_cab_doc(double cabinet_sub[c][s], int cabinet_doc[d]) {
    int changed = 0;

    for (int i = 0; i < d; i++) {
        double min_dist = DBL_MAX;
        int best_cab = -1;

        for (int j = 0; j < c; j++) {
            double dist = 0.0;

            for (int k = 0; k < s; k++) {
                double diff = matrix[i][k] - cabinet_sub[j][k];
                //dist += (matrix[i][k] - cabinet_sub[j][k]) * (matrix[i][k] - cabinet_sub[j][k]);
                dist += diff * diff;
            }

            if (dist < min_dist) {
                min_dist = dist;
                best_cab = j;
            }
        }

        if (best_cab != cabinet_doc[i]) {
            cabinet_doc[i] = best_cab;
            changed = 1;
        }
    }

    return changed;
}


void update_centroids(double cabinet_sub[c][s], int *cabinet_doc, int *global_count,int local_start, int local_size) {
    int count_cab[c];
    double local_sub[c][s];

    memset(count_cab, 0, c * sizeof(int));
    memset(local_sub, 0, c * s * sizeof(double));

    // sum scores
    for (int i = 0; i < local_size; i++) {
        count_cab[cabinet_doc[i]]++;
        
        for (int j = 0; j < s; j++) {
            local_sub[cabinet_doc[i]][j] += matrix[local_start + i][j];
        }
    }

    MPI_Allreduce(local_sub, cabinet_sub, c * s, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(count_cab, global_count, c, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

    // divide by count
    for (int i = 0; i < c; i++) {

        if (global_count[i] == 0) {
            continue;
        }

        double inv = 1.0 / global_count[i];

        for (int j = 0; j < s; j++) {
            cabinet_sub[i][j] *= inv;
        }
    }
}


void determine_cab_doc(double cabinet_sub[c][s], int cabinet_doc[d]) {
    update_centroids(cabinet_sub, cabinet_doc);

    while (1) {
        int changed = 0;
        
        changed = new_cab_doc(cabinet_sub, cabinet_doc);

        if (changed == 0) {
            break;
        }

        update_centroids(cabinet_sub, cabinet_doc);
    }
}



int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);

    int id, p;

    MPI_Comm_rank(MPI_COMM_WORLD, &id);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    if (argc < 2) {
        if (id == 0) fprintf(stderr, "Usage: %s <input_file>\n", argv[0]);
        MPI_Finalize();
        exit(1);
    }


    char *file = argv[1];
    //double exec_time = 0.0;
    double elapsed_time = 0.0;

    read_file(file);

    //exec_time = -omp_get_wtime();

    MPI_Barrier(MPI_COMM_WORLD);
    elapsed_time = -MPI_Wtime();

    int local_start = BLOCK_LOW(id, p, d);
    int local_size  = BLOCK_SIZE(id, p, d);

    int *cabinet_doc = malloc(local_size * sizeof(int));

    for (int i = 0; i < local_size; i++) {
        cabinet_doc[i] = (local_start + i) % c;
    }

    double cabinet_sub[c][s];

    //determine_cab_doc(cabinet_sub, cabinet_doc);

    int global_count[c];

    update_centroids(cabinet_sub, cabinet_doc, global_count,local_start, local_size);

    while (1) {
        int changed = 0;
        
        changed = new_cab_doc(cabinet_sub, cabinet_doc);

        if (changed == 0) {
            break;
        }

        update_centroids(cabinet_sub, cabinet_doc, local_start, local_size);
    }


    exec_time += omp_get_wtime();
    fprintf(stderr, "%.1fs\n", exec_time);

    FILE *fout = fopen("output.txt", "w");

    for (int i = 0; i < d; i++) {
        printf("%d\n", cabinet_doc[i]);
        fprintf(fout, "%d\n", cabinet_doc[i]);
        
    }

    fclose(fout);
    MPI_Finalize();

    return 0;
}
